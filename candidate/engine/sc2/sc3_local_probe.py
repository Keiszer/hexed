#!/usr/bin/env python3
"""S-C3 local witness/K/B offline diagnostics (Tier-3 fixed-input contrasts).

Fixed in advance (record not published).
Authority:
the local design note as superseded by the local-adjust design note (Add-C1..C8)
and -np6.md M1..M6. Imports the pinned replay tool read-only; writes NOTHING
(verdicts are machine lines on stdout; the runner preserves logs/scripts).
No device, no greedy feed, no factorial arm. Exit: 0 pass, 1 gate fail,
2 refusal, 3 tool fail.
"""

import argparse
import hashlib
import importlib.util
import json
import math
import os
import re
import struct
import sys
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
_spec = importlib.util.spec_from_file_location(
    "sc3_logits_replay_pinned", os.path.join(_HERE, "sc3_logits_replay.py"))
R = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(R)

import numpy as np  # noqa: E402  (pinned module already imported it)

WT_ROOT = R.WT_ROOT
EVID = os.path.join(WT_ROOT, "engine/logs/sc3-repack/2026-12-18-local-witness")
J3_DIR = os.path.join(WT_ROOT, "engine/logs/sc3-repack/2026-12-18-j3-rope/run1")

FROZEN_JSONL_SHA = "93c41d3cdad5c75c5610386f400dd754b87333c39c6e94bf1d5cf4832083bf52"
FROZEN_RAW_SHA = "c8e03164ed06cbda248a5b56e9705b163853d3511c29a79818fbb491dcdfaf14"
FROZEN_RAW_SIZE = 622329856
FROZEN_ROW_BYTES = 151936 * 4
GUARD_LANES = [1402, 1890, 3083, 3084, 3486, 3742, 4484, 5172, 5620, 5766]
SWI_ASC_BITS = 0x3D191C7F
OBS_CHAINED_X2_ERR = 0.0104293823
EPS32 = np.float32(R.EPS_F32)


class Refuse(Exception):
    def __init__(self, field, detail=""):
        super().__init__(f"field={field} detail={detail}")
        self.field, self.detail = field, detail


def refuse(field, detail=""):
    raise Refuse(field, detail)


def log(line):
    print(line, flush=True)


def local_env():
    # pinned env discipline (exe/version/numpy/threads) via the pinned tool
    R.env_check()
    if os.environ.get("PYTHONDONTWRITEBYTECODE") != "1":
        refuse("env_PYTHONDONTWRITEBYTECODE",
               f"got={os.environ.get('PYTHONDONTWRITEBYTECODE')!r} want=1")
    td = os.environ.get("TMPDIR") or ""
    if not td or td == "/tmp" or td.startswith("/tmp/"):
        refuse("env_TMPDIR", f"got={td!r} want=<WT EVID>/scratch/tmp")
    log(f"LOCALPROBE_ENV exe={sys.executable} numpy={np.__version__} "
        f"PYTHONDONTWRITEBYTECODE=1 TMPDIR={td}")


def f32bits(x):
    return struct.unpack("<I", struct.pack("<f", float(np.float32(x))))[0]


def f32v(a):
    return np.asarray(a, dtype=np.float32)


# ---------------- stepwise DSP sims (frozen associations) ----------------

def rsqrt_step(m):
    m = np.float32(m)
    if not (m > np.float32(0.0)):
        return np.float32(0.0)
    y = np.float32(struct.unpack("<f", struct.pack(
        "<I", (0x5F3759DF - (f32bits(m) >> 1)) & 0xFFFFFFFF))[0])
    for _ in range(3):
        # C: y = y * (1.5f - 0.5f*m*y*y), inner product left-assoc ((0.5*m)*y)*y
        inner = np.float32(np.float32(1.5) -
                           np.float32(np.float32(np.float32(np.float32(0.5) * m) * y) * y))
        y = np.float32(y * inner)
    return y


def _vhsum(a):
    s = np.float32(0.0)
    for j in range(a.shape[0]):
        s = np.float32(s + a[j])
    return s


def rmsnorm_step(x_in, gamma_in):
    x = f32v(x_in).reshape(-1)
    g = f32v(gamma_in).reshape(-1)
    n = x.size
    if g.size != n:
        refuse("rmsnorm_step_gamma_size", f"n={n} g={g.size}")
    accs = [np.zeros(32, dtype=np.float32) for _ in range(4)]
    i = 0
    while i + 128 <= n:
        for k in range(4):
            v = x[i + k * 32:i + (k + 1) * 32]
            accs[k] = np.float32(accs[k] + np.float32(v * v))
        i += 128
    while i + 32 <= n:
        v = x[i:i + 32]
        accs[0] = np.float32(accs[0] + np.float32(v * v))
        i += 32
    ss = np.float32(np.float32(_vhsum(accs[0]) + _vhsum(accs[1])) +
                    np.float32(_vhsum(accs[2]) + _vhsum(accs[3])))
    while i < n:
        ss = np.float32(ss + np.float32(x[i] * x[i]))
        i += 1
    mean = np.float32(ss / np.float32(n))
    inv = rsqrt_step(np.float32(mean + EPS32))
    out = np.float32(np.float32(x * inv) * g)
    return out, inv, ss


EXP2_COEFFS = [np.float32(v) for v in (
    1.5252734e-05, 0.0001540353, 0.0013333558, 0.0096181286,
    0.0555041097, 0.2402265072, 0.6931471825, 1.0)]


def exp2_step(z_in):
    z = np.minimum(np.maximum(f32v(z_in), np.float32(-126.0)), np.float32(126.0))
    ni = np.trunc(z).astype(np.int32)
    f0 = np.float32(z - ni.astype(np.float32))
    ni = ni + (f0 > np.float32(0.5)).astype(np.int32) - (f0 < np.float32(-0.5)).astype(np.int32)
    f = np.float32(z - ni.astype(np.float32))
    p = np.full(z.shape, EXP2_COEFFS[0], dtype=np.float32)
    for c in EXP2_COEFFS[1:]:
        p = np.float32(np.float32(p * f) + c)
    ebits = ((ni.astype(np.uint32) + np.uint32(127)) << np.uint32(23))
    scale = ebits.view(np.float32)
    return np.float32(p * scale)


def recip_step(d_in):
    d = np.ascontiguousarray(f32v(d_in))
    ybits = (np.uint32(0x7EF311C3) - d.view(np.uint32))
    y = ybits.view(np.float32).copy()
    two = np.float32(2.0)
    for _ in range(3):
        t = np.float32(two - np.float32(d * y))
        y = np.float32(y * t)
    return y


def sigmoid_step(g_in):
    g = f32v(g_in)
    z = np.float32(g * np.float32(-1.4426950409))
    return recip_step(np.float32(exp2_step(z) + np.float32(1.0)))


def swiglu_step(gate, up):
    g = f32v(gate)
    silu = np.float32(g * sigmoid_step(g))
    return np.float32(silu * f32v(up))


def _halfaway(v):
    v = f32v(v)
    n = np.trunc(v).astype(np.int32)
    fr = np.float32(v - n.astype(np.float32))
    n = n + (fr >= np.float32(0.5)).astype(np.int32) - (fr <= np.float32(-0.5)).astype(np.int32)
    return np.clip(n, -127, 127).astype(np.int32)


def quant_g_dsp(x_in):
    """DSP recip+guard quantiser. Returns (qa int32, asc np.float32, danger mask)."""
    x = f32v(x_in).reshape(-1)
    if not np.all(np.isfinite(x)):
        raise R.ToolFail("quant_g_dsp_nonfinite")
    amax = np.float32(np.max(np.abs(x))) if x.size else np.float32(0.0)
    if amax == np.float32(0.0):
        return np.zeros(x.shape, dtype=np.int32), np.float32(0.0), np.zeros(x.shape, dtype=bool)
    asc = np.float32(amax / np.float32(127.0))
    scalar_all = not (asc >= np.float32(1e-30))
    recip = np.float32(1.0) if scalar_all else np.float32(np.float32(1.0) / asc)
    y = np.float32(x * recip)
    nv = np.trunc(y).astype(np.int32)
    frac = np.float32(y - nv.astype(np.float32))
    adj = ((frac > np.float32(0.5)).astype(np.int32) -
           (frac < np.float32(-0.5)).astype(np.int32))
    qa = np.clip(nv + adj, -127, 127).astype(np.int32)
    af = np.abs(frac)
    if scalar_all:
        danger = np.ones(x.shape, dtype=bool)
    else:
        danger = (af > np.float32(0.499)) & (af < np.float32(0.501))
    if np.any(danger):
        qa[danger] = _halfaway(np.float32(x[danger] / asc))
    return qa, asc, danger


def _tile_step(vacc, intdot, scale_f32):
    return np.float32(vacc + np.float32(np.float32(intdot) * np.float32(scale_f32)))


def tile_gemv628_step(dec, qa, asc, resid=None):
    codes = dec["codes"]
    scales32 = dec["scales"].astype(np.float32)
    Rr, K = codes.shape
    nb = K // 32
    codes_b = codes.reshape(Rr, nb, 32).astype(np.int32)
    qa_b = np.asarray(qa, dtype=np.int32).reshape(nb, 32)
    vacc = np.zeros(Rr, dtype=np.float32)
    for kt in range(nb):
        intdot = codes_b[:, kt, :] @ qa_b[kt, :]
        vacc = _tile_step(vacc, intdot.astype(np.float32), scales32[:, kt])
    prod = np.float32(vacc * np.float32(asc))
    if resid is None:
        return prod, vacc
    return np.float32(f32v(resid).reshape(-1) + prod), vacc


def bitdiff(a, b):
    ua = f32v(a).reshape(-1).view(np.uint32)
    ub = f32v(b).reshape(-1).view(np.uint32)
    idx = np.nonzero(ua != ub)[0]
    return int(idx.size), idx


# ---------------- context helpers ----------------

class CtxWrap:
    def __init__(self):
        self.ctx = R.verify_pins()
        R.open_ctx_files(self.ctx)
        self.norms_pack = R.load_norms(self.ctx, "pack")
        self._norms_native = None
        self._dec_pack = {}
        self._dec_native = {}
        self._snaps = {}

    @property
    def norms_native(self):
        if self._norms_native is None:
            self._norms_native = R.load_norms(self.ctx, "native")
        return self._norms_native

    def snap(self, pos):
        if pos not in self._snaps:
            path = os.path.join(R.DUMPS_DIR, f"pos{pos}", "S.bin")
            if os.path.getsize(path) != R.S_BYTES:
                refuse(f"S_size_pos{pos}", path)
            self._snaps[pos] = np.fromfile(path, dtype="<f4")
        return self._snaps[pos]

    def splane(self, pos, L, sub):
        return R.plane(self.ctx, self.snap(pos), R.stage_off(self.ctx, L, R.STG[sub]),
                       {"xn": 2048, "xn2": 2048, "x1": 2048, "x2": 2048, "gate": 6144,
                        "up": 6144, "swi": 6144, "q": 2048, "k": 1024, "v": 1024,
                        "attn": 2048, "qpre": 2048, "qn": 2048, "kpre": 1024, "kn": 1024}[sub])

    def semb(self, pos):
        return R.plane(self.ctx, self.snap(pos), self.ctx.hdr["x_off"], 2048)

    def sxfin(self, pos):
        return R.plane(self.ctx, self.snap(pos), self.ctx.hdr["xfin_off"], 2048)

    def dec_pack(self, name, blocked=False):
        if name not in self._dec_pack:
            self._dec_pack[name] = R.decode_pack(self.ctx, name)
        dec = self._dec_pack[name]
        if blocked:
            R.make_blocked(dec, need_f64=False)
        return dec

    def dec_native(self, name, blocked=False):
        if name not in self._dec_native:
            self._dec_native[name] = R.decode_native(self.ctx, name)
        dec = self._dec_native[name]
        if blocked:
            R.make_blocked(dec, need_f64=False)
        return dec


# ---------------- units (incl. M2 sentinel, NW4 synthetic) ----------------

def _expect(name, cond, detail=""):
    log(f"LOCAL_UNIT name={name} ok={1 if cond else 0} {detail}")
    if not cond:
        raise R.ToolFail(f"unit_{name} {detail}")
    return True


def sentinel_m2():
    # synthetic distinct (pos,head,dim); hand matmul on identically F16-stored values
    tmax = 4

    def kval(t, h, d):
        return np.float32(((t * 1009 + h * 101 + d * 7) % 23 - 11) / 7.0)

    def vval(t, h, d):
        return np.float32(((t * 733 + h * 57 + d * 13) % 29 - 14) / 5.0)

    def qval(h, d):
        return np.float32(((h * 311 + d * 17) % 19 - 9) / 4.0)

    Kraw = np.empty((tmax, 1024), dtype=np.float32)
    Vraw = np.empty((tmax, 1024), dtype=np.float32)
    for t in range(tmax):
        for h in range(8):
            for d in range(128):
                Kraw[t, h * 128 + d] = kval(t, h, d)
                Vraw[t, h * 128 + d] = vval(t, h, d)
    q = np.empty(2048, dtype=np.float32)
    for h in range(16):
        for d in range(128):
            q[h * 128 + d] = qval(h, d)
    scale = 1.0 / math.sqrt(128.0)

    def hand(Kst, Vst):
        out = np.empty((16, 128), dtype=np.float64)
        Q = q.reshape(16, 128).astype(np.float64)
        for kvh in range(8):
            Ks = Kst[:, kvh * 128:(kvh + 1) * 128]
            Vs = Vst[:, kvh * 128:(kvh + 1) * 128]
            for gi in range(2):
                h = kvh * 2 + gi
                sc = (Ks @ Q[h]) * scale
                e = np.exp(sc - np.max(sc))
                w = e / np.sum(e)
                out[h] = w @ Vs
        return out.reshape(-1)

    Kst = np.stack([R.kv_store(Kraw[t], "F16") for t in range(tmax)])
    Vst = np.stack([R.kv_store(Vraw[t], "F16") for t in range(tmax)])
    got = R.attention(q, Kst, Vst).astype(np.float64)
    want = hand(Kst, Vst)
    mx = float(np.max(np.abs(got - want)))
    got2 = R.attention(q, Kst[:2], Vst[:2]).astype(np.float64)
    want2 = hand(Kst[:2], Vst[:2])
    mx2 = float(np.max(np.abs(got2 - want2)))
    causal_diff = float(np.max(np.abs(got - got2)))
    # pinned attention() returns an f32 plane: ulp floor at |out|~10 is ~1e-6,
    # so the grouping/causality sentinel (O(1) signal) is gated at 2e-6.
    ok = (mx <= 2e-6 and mx2 <= 2e-6 and causal_diff > 1e-3)
    _expect("m2_sentinel_attention", ok,
            f"maxabs={mx:.3g} maxabs_t2={mx2:.3g} causal_diff={causal_diff:.3g}")
    return ok


def _row_argmin(rows, snap):
    m = [float(np.max(np.abs(np.asarray(r, dtype=np.float64) - np.asarray(snap, dtype=np.float64))))
         for r in rows]
    return int(np.argmin(m)), m


def run_units():
    # tile step exact
    v = _tile_step(np.float32(0.0), np.array([127.0], dtype=np.float32),
                   np.array([2.0], dtype=np.float32))
    _expect("tile_step1", float(v[0]) == 254.0, f"got={float(v[0])}")
    v2 = _tile_step(v, np.array([-8.0], dtype=np.float32),
                    np.array([0.5], dtype=np.float32))
    _expect("tile_step2", float(v2[0]) == 250.0, f"got={float(v2[0])}")
    # quantiser ties (asc=1 via amax=127)
    x = np.array([127, -127, 0.5, -0.5, -29.5, 2.5, -2.5], dtype=np.float32)
    qa_t, asc_t = R.quant_g(x)
    qa_d, asc_d, _ = quant_g_dsp(x)
    want = [127, -127, 1, -1, -30, 3, -3]
    _expect("quant_tie_true", list(qa_t) == want and f32bits(asc_t) == f32bits(1.0),
            f"got={list(qa_t)} asc={asc_t}")
    _expect("quant_tie_dsp", list(qa_d) == want, f"got={list(qa_d)}")
    # exp2 exact points
    e = exp2_step(np.array([0.0, 1.0, -1.0], dtype=np.float32))
    _expect("exp2_points", list(e.astype(np.float64)) == [1.0, 2.0, 0.5], f"got={list(e)}")
    # approx scalar helpers
    _expect("rsqrt4", abs(float(rsqrt_step(np.float32(4.0))) - 0.5) <= 1e-6,
            f"got={float(rsqrt_step(np.float32(4.0))):.9g}")
    _expect("recip2", abs(float(recip_step(np.array([2.0], dtype=np.float32))[0]) - 0.5) <= 1e-6)
    _expect("sigmoid0", abs(float(sigmoid_step(np.array([0.0], dtype=np.float32))[0]) - 0.5) <= 1e-6)
    # rmsnorm const: ss exact 8192, out ~1
    out, inv, ss = rmsnorm_step(np.full(2048, 2.0, dtype=np.float32),
                                np.ones(2048, dtype=np.float32))
    _expect("rmsnorm_const_ss", float(ss) == 8192.0, f"ss={float(ss)} inv={float(inv):.9g}")
    _expect("rmsnorm_const_out", float(np.max(np.abs(out.astype(np.float64) - 1.0))) <= 1e-5,
            f"maxerr={float(np.max(np.abs(out.astype(np.float64)-1.0))):.3g}")
    # NW4 synthetic row-choice (helper used by wverify)
    rows = []
    for r in range(4):
        rows.append((np.arange(2048, dtype=np.float32) % 17 - 8) * np.float32(1.0 + r) +
                    np.float32(r * 100))
    ok = all(_row_argmin(rows, rows[r])[0] == r for r in range(4))
    swapped = [rows[3], rows[1], rows[2], rows[0]]
    ok_swap = _row_argmin(swapped, rows[3])[0] != 3
    _expect("nw4_synthetic_rowchoice", ok and ok_swap,
            f"straight={ok} swapped_detected={ok_swap}")
    sentinel_m2()
    log("LOCAL_UNITALL verdict=PASS")
    return True


# ---------------- M1 trig ----------------

def do_m1():
    local_env()
    cw = CtxWrap()
    trig = cw.ctx.trig.reshape(32, 2, 64).astype(np.float32)
    # pos0 pinned row exact
    pos0_ok = bool(np.all(trig[0, 0] == np.float32(1.0)) and np.all(trig[0, 1] == np.float32(0.0)))
    log(f"LOCAL_M1 pos=0 check=pos0_cos1_sin0 ok={1 if pos0_ok else 0}")
    if not pos0_ok:
        log("LOCAL_M1_VERDICT verdict=TRIG_OPEN")
        return 1
    routes_ok = True
    ts_iter = np.float32(np.float32(1e6) ** np.float32(-2.0 / 128.0))
    for pos in range(7):
        # (b) double
        cb = np.empty(64, dtype=np.float32); sb = np.empty(64, dtype=np.float32)
        cc = np.empty(64, dtype=np.float32); sc_ = np.empty(64, dtype=np.float32)
        cd = np.empty(64, dtype=np.float32); sd = np.empty(64, dtype=np.float32)
        th = np.float32(pos)
        for i in range(64):
            freq_d = 1e6 ** (-2.0 * i / 128.0)
            ang_d = pos * freq_d
            cb[i] = np.float32(math.cos(ang_d)); sb[i] = np.float32(math.sin(ang_d))
            cc[i] = np.float32(np.cos(th)); sc_[i] = np.float32(np.sin(th))
            th = np.float32(th * ts_iter)
            exp_i = np.float32(np.float32(-2.0) * np.float32(i) / np.float32(128.0))
            freq_i = np.float32(np.float32(1e6) ** exp_i)
            ang_i = np.float32(np.float32(pos) * freq_i)
            cd[i] = np.float32(np.cos(ang_i)); sd[i] = np.float32(np.sin(ang_i))

        def mx(route_c, route_s):
            pin_c = trig[pos, 0].astype(np.float64); pin_s = trig[pos, 1].astype(np.float64)
            m = max(float(np.max(np.abs(route_c.astype(np.float64) - pin_c))),
                    float(np.max(np.abs(route_s.astype(np.float64) - pin_s))))
            bd = max(int(np.max(np.abs(route_c.view(np.uint32).astype(np.int64) -
                                        trig[pos, 0].view(np.uint32).astype(np.int64)))),
                     int(np.max(np.abs(route_s.view(np.uint32).astype(np.int64) -
                                        trig[pos, 1].view(np.uint32).astype(np.int64)))))
            return m, bd
        for rname, rc, rs, lim in (("double", cb, sb, 1e-6), ("cpuiter", cc, sc_, 5e-5),
                                   ("peri", cd, sd, 5e-5)):
            m, bd = mx(rc, rs)
            ok = m <= lim
            routes_ok = routes_ok and ok
            log(f"LOCAL_M1 pos={pos} route={rname} maxabs={m:.9g} maxbitdiff={bd} ok={1 if ok else 0}")
    j3_ok = True
    for p in (1, 3):
        for pl in ("qpost", "kpost"):
            fd = os.path.join(J3_DIR, f"vt_p{p}_{pl}_d.f64")
            ff = os.path.join(J3_DIR, f"vt_p{p}_{pl}_f.f32")
            if not (os.path.isfile(fd) and os.path.isfile(ff)):
                j3_ok = False
                log(f"LOCAL_M1_J3 pos={p} plane={pl} missing=1")
                continue
            d = np.fromfile(fd, dtype="<f8"); f = np.fromfile(ff, dtype="<f4")
            if d.size != f.size or d.size == 0:
                j3_ok = False
                log(f"LOCAL_M1_J3 pos={p} plane={pl} size_mismatch={d.size}/{f.size}")
                continue
            diff = f.astype(np.float64) - d
            log(f"LOCAL_M1_J3 pos={p} plane={pl} n={d.size} maxabs={float(np.max(np.abs(diff))):.9g} "
                f"rms={float(np.sqrt(np.mean(diff*diff))):.9g}")
    verdict = "TRIG_ULP_PASS" if (routes_ok and j3_ok) else "TRIG_OPEN"
    log(f"LOCAL_M1_VERDICT verdict={verdict}")
    return 0 if verdict == "TRIG_ULP_PASS" else 1


# ---------------- K ----------------

def k_stage(cw, pos, L):
    x1 = cw.splane(pos, L, "x1"); xn2s = cw.splane(pos, L, "xn2")
    gates = cw.splane(pos, L, "gate"); ups = cw.splane(pos, L, "up")
    swis = cw.splane(pos, L, "swi"); x2s = cw.splane(pos, L, "x2")
    gamma = cw.norms_pack[f"blk.{L}.ffn_norm.weight"]
    xn2c, inv, ss = rmsnorm_step(x1, gamma)
    res = {}
    res["xn2"] = xn2c
    qa_t_xn2, asc_t_xn2 = R.quant_g(xn2s)
    qa_d_xn2, asc_d_xn2, _ = quant_g_dsp(xn2s)
    res["quant_xn2_diff"] = int(np.count_nonzero(qa_t_xn2 != qa_d_xn2))
    res["asc_xn2_bits"] = f32bits(asc_d_xn2)
    results = {"xn2": xn2c}
    for kind, refname in (("ffn_gate", "gate"), ("ffn_up", "up")):
        dec = cw.dec_pack(f"blk.{L}.{kind}.weight")
        qa = qa_d_xn2
        out, _ = tile_gemv628_step(dec, qa, asc_d_xn2, resid=None)
        results[refname] = out
    swic = swiglu_step(gates, ups)
    results["swi"] = swic
    qa_t_swi, asc_t_swi = R.quant_g(swis)
    qa_d_swi, asc_d_swi, danger_swi = quant_g_dsp(swis)
    res["quant_swi_diff"] = int(np.count_nonzero(qa_t_swi != qa_d_swi))
    res["asc_swi_bits"] = f32bits(asc_d_swi)
    res["danger_swi"] = danger_swi
    decd = cw.dec_pack(f"blk.{L}.ffn_down.weight")
    x2c, _ = tile_gemv628_step(decd, qa_d_swi, asc_d_swi, resid=x1)
    results["x2"] = x2c
    refs = {"xn2": xn2s, "gate": gates, "up": ups, "swi": swis, "x2": x2s}
    allok = True
    for st in ("xn2", "gate", "up", "swi", "x2"):
        bd, idx = bitdiff(results[st], refs[st])
        mm = float(np.max(np.abs(results[st].astype(np.float64) - refs[st].astype(np.float64)))) \
            if refs[st].size else 0.0
        ok = (bd == 0)
        allok = allok and ok
        extra = ""
        if bd:
            extra = " first10=" + ",".join(str(int(i)) for i in idx[:10])
        log(f"LOCAL_K1 pos={pos} layer={L} stage={st} bitdiff={bd} n={refs[st].size} "
            f"maxabs={mm:.9g} pass={1 if ok else 0}{extra}")
    log(f"LOCAL_K1QUANT pos={pos} layer={L} act=xn2 qa_diff={res['quant_xn2_diff']} "
        f"asc_bits=0x{res['asc_xn2_bits']:08x}")
    log(f"LOCAL_K1QUANT pos={pos} layer={L} act=swi qa_diff={res['quant_swi_diff']} "
        f"asc_bits=0x{res['asc_swi_bits']:08x}")
    log(f"LOCAL_K1RMS pos={pos} layer={L} ss={float(ss):.9g} inv={float(inv):.9g} "
        f"inv_bits=0x{f32bits(inv):08x}")
    allok = allok and res["quant_xn2_diff"] == 0 and res["quant_swi_diff"] == 0
    res["ok"] = allok
    res["qa_swi_true"] = qa_t_swi
    res["qa_swi_dsp"] = qa_d_swi
    res["asc_swi"] = asc_d_swi
    return res


def tie_audit(cw, pos, L):
    swi = cw.splane(pos, L, "swi")
    qa_t, asc_t = R.quant_g(swi)
    asc = np.float32(asc_t)
    qd = np.float32(swi / asc)
    trunc = np.trunc(qd)
    frac = np.float32(qd - trunc)
    dist = np.abs(np.abs(frac) - np.float32(0.5)).astype(np.float64)
    order = np.argsort(dist)
    near = int(order[0]); run = int(order[1])
    guard = [int(i) for i in np.nonzero(
        (np.abs(frac) > np.float32(0.499)) & (np.abs(frac) < np.float32(0.501)))[0]]
    return {"asc": asc, "qd": qd, "frac": frac, "dist": dist, "nearest": near,
            "runner": run, "guard": guard, "qa_true": qa_t}


def do_k():
    local_env()
    try:
        run_units()
    except R.ToolFail as e:
        log(f"LOCAL_K_UNITFAIL detail={e}")
        return 1
    cw = CtxWrap()
    main = k_stage(cw, 2, 11)
    ok_main = bool(main["ok"])
    # K2
    ta = tie_audit(cw, 2, 11)
    ratio = float(ta["dist"][ta["runner"]] / ta["dist"][ta["nearest"]]) \
        if ta["dist"][ta["nearest"]] > 0 else float("inf")
    qa_d = main["qa_swi_dsp"]
    is_tie = bool(abs(float(ta["frac"][5620])) == 0.5) if ta["nearest"] == 5620 else False
    k2_ok = (f32bits(ta["asc"]) == SWI_ASC_BITS and ta["guard"] == GUARD_LANES and
             ta["nearest"] == 5620 and ratio >= 10.0 and
             int(ta["qa_true"][5620]) == -29 and int(qa_d[5620]) == -29 and not is_tie)
    log(f"LOCAL_K2 asc_bits=0x{f32bits(ta['asc']):08x} guard={','.join(str(i) for i in ta['guard'])} "
        f"nearest={ta['nearest']} dist={float(ta['dist'][ta['nearest']]):.9g} "
        f"runner={ta['runner']} runner_dist={float(ta['dist'][ta['runner']]):.9g} ratio={ratio:.9g} "
        f"qa5620_true={int(ta['qa_true'][5620])} qa5620_dsp={int(qa_d[5620])} pass={1 if k2_ok else 0}")
    log(f"LOCAL_K2BOUND lane=5620 snap_qd={float(ta['qd'][5620]):.9g} snap_frac={float(ta['frac'][5620]):.9g} "
        f"dist_qd={float(ta['dist'][5620]):.9g} is_exact_tie={1 if is_tie else 0} "
        f"rounding_boundary=1 flip_iff_chained_qd_le=-29.5")
    danger = [int(i) for i in np.nonzero(main["danger_swi"])[0]]
    log(f"LOCAL_K2RECIPGUARD lanes={','.join(str(i) for i in danger)}")
    # K3
    decd = cw.dec_pack("blk.11.ffn_down.weight")
    codes = decd["codes"]; scales = decd["scales"]
    asc_f = float(ta["asc"])
    preds = {}
    k3_ok = True
    for lane in GUARD_LANES:
        kt = lane // 32
        delta = np.abs(asc_f * scales[:, kt] * codes[:, lane].astype(np.float64))
        row = int(np.argmax(delta)); mx = float(delta[row])
        preds[lane] = (mx, row)
        log(f"LOCAL_K3 lane={lane} kt={kt} pred_maxabs={mx:.9g} pred_row={row}")
    best_lane = max(preds, key=lambda l: preds[l][0])
    others_max = max(v[0] for l, v in preds.items() if l != 5620)
    k3_ok = (best_lane == 5620 and 0.0103 <= preds[5620][0] <= 0.0105 and
             preds[5620][1] == 1999 and others_max <= 0.007 and
             abs(preds[5620][0] - OBS_CHAINED_X2_ERR) <= 5e-6)
    log(f"LOCAL_K3GATE argmax_lane={best_lane} pred5620={preds[5620][0]:.9g} row={preds[5620][1]} "
        f"others_max={others_max:.9g} obs_diff={abs(preds[5620][0]-OBS_CHAINED_X2_ERR):.9g} "
        f"pass={1 if k3_ok else 0}")
    # controls
    c10 = k_stage(cw, 2, 10)
    ta10 = tie_audit(cw, 2, 10)
    d10_swi = float(ta10["dist"][ta10["nearest"]]) * float(ta10["asc"])
    log(f"LOCAL_KCTRL_TIE pos=2 layer=10 nearest={ta10['nearest']} dist_qd={float(ta10['dist'][ta10['nearest']]):.9g} "
        f"dist_swi={d10_swi:.9g} guard_count={len(ta10['guard'])}")
    c12 = k_stage(cw, 2, 12)
    main_dist = float(ta["dist"][5620])
    for p in (0, 1, 3, 4, 5, 6):
        tap = tie_audit(cw, p, 11)
        nd = float(tap["dist"][tap["nearest"]])
        log(f"LOCAL_KCTRL_TIE pos={p} layer=11 nearest={tap['nearest']} dist_qd={nd:.9g} "
            f"guard_count={len(tap['guard'])} dist_gt_main={1 if nd > main_dist else 0}")
    ctrl_ok = bool(c10["ok"] and c12["ok"])
    verdict_ok = bool(ok_main and k2_ok and k3_ok and ctrl_ok)
    log(f"LOCAL_K verdict={'K-FIXEDTIE_PASS' if verdict_ok else 'K-FIXEDTIE_FAIL'} "
        f"k1_main={1 if ok_main else 0} k2={1 if k2_ok else 0} k3={1 if k3_ok else 0} "
        f"ctrl_bitdiff={1 if ctrl_ok else 0}")
    return 0 if verdict_ok else 1


def do_kc():
    local_env()
    cw = CtxWrap()
    norms = cw.norms_pack
    trig = cw.ctx.trig.reshape(32, 2, 64)
    kvK = [np.zeros((7, 1024), dtype=np.float64) for _ in range(R.NL)]
    kvV = [np.zeros((7, 1024), dtype=np.float64) for _ in range(R.NL)]
    flips_all = {}
    cand_lines = []
    for pos in range(3):
        cos64 = trig[pos, 0]; sin64 = trig[pos, 1]
        cur = cw.ctx.rowcache[pos * 2048:(pos + 1) * 2048].copy()
        for L in range(12):
            gn = f"blk.{L}."
            planes = {}
            planes["xn"] = R.rmsnorm(cur, norms[gn + "attn_norm.weight"])
            for kind, outkey in (("attn_q", "qpre"), ("attn_k", "kpre"), ("attn_v", "v")):
                dec = cw.dec_pack(f"blk.{L}.{kind}.weight", blocked=True)
                planes[outkey] = R.gemv_pure(dec, planes["xn"], "G").astype(np.float32)
            qn = R.rmsnorm_heads(planes["qpre"], norms[gn + "attn_q_norm.weight"], R.N_HEAD)
            kn = R.rmsnorm_heads(planes["kpre"], norms[gn + "attn_k_norm.weight"], R.N_KV)
            planes["q"] = R.rope(qn, R.N_HEAD, cos64, sin64)
            planes["k"] = R.rope(kn, R.N_KV, cos64, sin64)
            kvK[L][pos] = R.kv_store(planes["k"], "BF16")
            kvV[L][pos] = R.kv_store(planes["v"], "BF16")
            planes["attn"] = R.attention(planes["q"], kvK[L][:pos + 1], kvV[L][:pos + 1])
            dec = cw.dec_pack(f"blk.{L}.attn_output.weight", blocked=True)
            planes["x1"] = (R.gemv_pure(dec, planes["attn"], "G") +
                            cur.astype(np.float64)).astype(np.float32)
            planes["xn2"] = R.rmsnorm(planes["x1"], norms[gn + "ffn_norm.weight"])
            for kind, outkey in (("ffn_gate", "gate"), ("ffn_up", "up")):
                dec = cw.dec_pack(f"blk.{L}.{kind}.weight", blocked=True)
                planes[outkey] = R.gemv_pure(dec, planes["xn2"], "G").astype(np.float32)
            planes["swi"] = R.swiglu(planes["gate"], planes["up"])
            if pos == 2 and L in (10, 11):
                swi_snap = cw.splane(2, L, "swi")
                qa_s, asc_s = R.quant_g(swi_snap)
                qa_c, asc_c = R.quant_g(planes["swi"])
                flips = [int(i) for i in np.nonzero(qa_s != qa_c)[0]]
                flips_all[L] = flips
                for lane in flips:
                    qd_c = float(np.float32(np.float32(planes["swi"][lane]) / np.float32(asc_c)))
                    log(f"LOCAL_KC_FLIP pos=2 layer={L} lane={lane} snap_qa={int(qa_s[lane])} "
                        f"ch_qa={int(qa_c[lane])} snap_swi={float(swi_snap[lane]):.9g} "
                        f"ch_swi={float(planes['swi'][lane]):.9g} ch_asc={float(asc_c):.9g} ch_qd={qd_c:.9g}")
                if not flips:
                    log(f"LOCAL_KC_FLIP pos=2 layer={L} lane=-1 flips=none")
                if L == 11:
                    for lane in GUARD_LANES:
                        qd_c = float(np.float32(np.float32(planes["swi"][lane]) / np.float32(asc_c)))
                        cand_lines.append(lane)
                        log(f"LOCAL_KC_CAND pos=2 layer=11 lane={lane} snap_swi={float(swi_snap[lane]):.9g} "
                            f"ch_swi={float(planes['swi'][lane]):.9g} snap_qa={int(qa_s[lane])} "
                            f"ch_qa={int(qa_c[lane])} ch_asc={float(asc_c):.9g} ch_qd={qd_c:.9g}")
            dec = cw.dec_pack(f"blk.{L}.ffn_down.weight", blocked=True)
            planes["x2"] = (R.gemv_pure(dec, planes["swi"], "G") +
                            planes["x1"].astype(np.float64)).astype(np.float32)
            cur = planes["x2"]
    exp_ok = (flips_all.get(10) == [] and flips_all.get(11) == [5620])
    log(f"LOCAL_KC_DIAG pos=2 L10_flips={flips_all.get(10)} L11_flips={flips_all.get(11)} "
        f"expected_match={1 if exp_ok else 0} verdict={'KC_MATCH' if exp_ok else 'KC_REOPENED'}")
    return 0 if exp_ok else 1


# ---------------- B ----------------

def do_b():
    local_env()
    sentinel_m2()
    cw = CtxWrap()
    lines = 0
    valid_ok = True
    for p in range(3, 7):
        for L in range(R.NL):
            q_snap = cw.splane(p, L, "q")
            attn_snap = cw.splane(p, L, "attn")
            outs = {}
            for kvname in ("BF16", "F16"):
                Kc = np.zeros((p + 1, 1024), dtype=np.float64)
                Vc = np.zeros((p + 1, 1024), dtype=np.float64)
                for t in range(p + 1):
                    Kc[t] = R.kv_store(cw.splane(t, L, "k"), kvname)
                    Vc[t] = R.kv_store(cw.splane(t, L, "v"), kvname)
                outs[kvname] = R.attention(q_snap, Kc, Vc)
            mb = R.vec_metrics(attn_snap, outs["BF16"])
            tol = 1e-3 * mb["amax_ref"]
            okv = bool(mb["finite"] and mb["maxabs"] <= tol and mb["cos"] >= 0.9999)
            valid_ok = valid_ok and okv
            log(f"LOCAL_BVAL pos={p} layer={L} maxabs={mb['maxabs']:.9g} maxref={mb['amax_ref']:.9g} "
                f"tol={tol:.9g} cos={mb['cos']:.12g} finite={1 if mb['finite'] else 0} pass={1 if okv else 0}")
            lines += 1
            md = R.vec_metrics(outs["F16"], outs["BF16"])
            log(f"LOCAL_BDELTA pos={p} layer={L} maxabs={md['maxabs']:.9g} rms={md['rms']:.9g} "
                f"cos={md['cos']:.12g}")
            lines += 1
            mf = R.vec_metrics(attn_snap, outs["F16"])
            log(f"LOCAL_BF16 pos={p} layer={L} maxabs={mf['maxabs']:.9g} rms={mf['rms']:.9g} "
                f"cos={mf['cos']:.12g} tol={1e-3*mf['amax_ref']:.9g}")
            lines += 1
            for actname in ("xn", "xn2", "swi"):
                act = cw.splane(p, L, actname)
                qa_g, asc_g = R.quant_g(act)
                rec_g = np.float64(asc_g) * qa_g.astype(np.float64)
                eg = rec_g - act.astype(np.float64)
                qa_b, da_b = R.quant_b_q80(act)
                rec_b = (da_b[:, None] * qa_b.astype(np.float64)).reshape(-1)
                eb = rec_b - act.astype(np.float64)
                log(f"LOCAL_BACT pos={p} layer={L} act={actname} "
                    f"g_maxabs={float(np.max(np.abs(eg))):.9g} g_rms={float(np.sqrt(np.mean(eg*eg))):.9g} "
                    f"b_maxabs={float(np.max(np.abs(eb))):.9g} b_rms={float(np.sqrt(np.mean(eb*eb))):.9g}")
                lines += 1
    log(f"LOCAL_BCOUNT lines={lines} expected=672")
    log(f"LOCAL_B verdict={'B_VALID_PASS' if valid_ok and lines == 672 else 'B_INVALID'}")
    return 0 if (valid_ok and lines == 672) else 1


# ---------------- W: NW1 / inter parser / wverify / w2 ----------------

def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            b = f.read(1 << 22)
            if not b:
                break
            h.update(b)
    return h.hexdigest()


def do_wnw1(args):
    local_env()
    cw = CtxWrap()
    # frozen index row shas (index sha pinned by verify_pins above)
    idx_path = os.path.join(R.W12_DIR, "consumer_index.jsonl")
    row_sha = {}
    with open(idx_path) as f:
        for line in f:
            row = json.loads(line)
            row_sha[int(row["row_index"])] = row["logits_sha256"]
    if sorted(row_sha) != list(range(1024)):
        refuse("wnw1_index_rows", f"n={len(row_sha)}")
    for r in (412, 413, 414, 415):
        if row_sha[r] != R.W12_ROW_SHA[r]:
            refuse(f"wnw1_index_row{r}", f"got={row_sha[r]} want={R.W12_ROW_SHA[r]}")
    jsha = sha256_file(args.jsonl) if os.path.isfile(args.jsonl) else ""
    rsize = os.path.getsize(args.raw) if os.path.isfile(args.raw) else -1
    hwhole = hashlib.sha256(); rows_ok = 0; rows_bad = []
    if rsize == FROZEN_RAW_SIZE:
        with open(args.raw, "rb") as f:
            for i in range(1024):
                b = f.read(FROZEN_ROW_BYTES)
                if len(b) != FROZEN_ROW_BYTES:
                    break
                hwhole.update(b)
                if hashlib.sha256(b).hexdigest() == row_sha[i]:
                    rows_ok += 1
                else:
                    rows_bad.append(i)
    rsha = hwhole.hexdigest() if rsize == FROZEN_RAW_SIZE else ""
    ok = (jsha == FROZEN_JSONL_SHA and rsha == FROZEN_RAW_SHA and
          rsize == FROZEN_RAW_SIZE and rows_ok == 1024)
    log(f"LOCAL_NW1 label={args.label} jsonl_sha={jsha} jsonl_ok={1 if jsha==FROZEN_JSONL_SHA else 0} "
        f"raw_sha={rsha} raw_ok={1 if rsha==FROZEN_RAW_SHA else 0} raw_size={rsize} "
        f"rows_ok={rows_ok}/1024 rows_bad_first={rows_bad[:5]} verdict={'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


INTER_SIZES = {"combined": 1638400, "lidonly": 1605632, "embonly": 32768}


class Inter:
    def __init__(self, path, variant):
        if variant not in INTER_SIZES:
            refuse("inter_variant", variant)
        if not os.path.isfile(path):
            refuse("inter_missing", path)
        size = os.path.getsize(path)
        if size != INTER_SIZES[variant]:
            refuse("inter_size", f"variant={variant} got={size} want={INTER_SIZES[variant]} path={path}")
        self.variant = variant
        self.data = np.fromfile(path, dtype="<f4")
        if self.data.size * 4 != size:
            refuse("inter_size_f32", f"got={self.data.size*4} want={size}")

    def lid_plane(self, pos, lid):
        # pos3-6 produced planes; pos0-2 also available from step0 rows
        if self.variant == "embonly":
            refuse("inter_lid_unsupported_embonly", f"pos={pos} lid={lid}")
        if pos <= 3:
            row = pos
            base = row * 229376 + lid * 8192
        else:
            s = pos - 3
            if self.variant == "combined":
                base = 925696 + (s - 1) * 237568 + lid * 8192
            else:
                base = 917504 + (s - 1) * 229376 + lid * 8192
        off = base // 4
        return self.data[off:off + 2048].copy()

    def lid_row_step0(self, row, lid):
        if self.variant == "embonly":
            refuse("inter_lid_unsupported_embonly", f"row={row} lid={lid}")
        off = (row * 229376 + lid * 8192) // 4
        return self.data[off:off + 2048].copy()

    def xfin_plane(self, pos):
        if self.variant == "lidonly":
            refuse("inter_xfin_unsupported_lidonly", f"pos={pos}")
        if self.variant == "embonly":
            off = pos * 8192 // 4 if pos <= 3 else None
            if pos <= 3:
                return self.data[off:off + 2048].copy()
            s = pos - 3
            off = s * 8192 // 4
            return self.data[off:off + 2048].copy()
        if pos == 3:
            off = 917504 // 4
        else:
            s = pos - 3
            off = (925696 + (s - 1) * 237568 + 229376) // 4
        return self.data[off:off + 2048].copy()


def snap_congener(cw, pos, lid):
    if lid == 0:
        return cw.semb(pos)
    return cw.splane(pos, lid - 1, "x2")


def do_wverify(args):
    local_env()
    cw = CtxWrap()
    variant = args.variant
    lid_inter = None; xfin_inter = None
    if variant == "combined":
        lid_inter = Inter(args.inter, "combined"); xfin_inter = lid_inter
    elif variant == "lidonly":
        lid_inter = Inter(args.inter, "lidonly")
    elif variant == "embonly":
        xfin_inter = Inter(args.inter, "embonly")
    elif variant == "merged":
        lid_inter = Inter(args.inter, "lidonly")
        if not args.xfin_inter:
            refuse("wverify_merged_xfin_missing", "need --xfin-inter (embonly)")
        xfin_inter = Inter(args.xfin_inter, "embonly")
    else:
        refuse("wverify_variant", variant)
    nw41_ok = True; nw42_ok = True; has41 = lid_inter is not None; has42 = xfin_inter is not None
    if has41:
        snap3 = {}
        for lid in range(28):
            snap3[lid] = snap_congener(cw, 3, lid)
        for lid in range(28):
            for r in range(4):
                cand = lid_inter.lid_row_step0(r, lid)
                mx = float(np.max(np.abs(cand.astype(np.float64) -
                                         snap3[lid].astype(np.float64))))
                log(f"LOCAL_NW41 lid={lid} row={r} vs_snap3_maxabs={mx:.9g}")
        for r in range(4):
            snapr = snap_congener(cw, r, 27)
            rows = [lid_inter.lid_row_step0(c, 27) for c in range(4)]
            am, ms = _row_argmin(rows, snapr)
            ok = (am == r)
            nw41_ok = nw41_ok and ok
            log(f"LOCAL_NW41GATE pos={r} lid=27 closest_row={am} maxabs={','.join(f'{v:.9g}' for v in ms)} "
                f"pass={1 if ok else 0}")
    if has42:
        dec_head = cw.dec_native("token_embd.weight", blocked=False)
        with open(args.raw, "rb") as rf:
            for j, pos in enumerate((3, 4, 5, 6)):
                xf = xfin_inter.xfin_plane(pos)
                lg = R.gemv_pure(dec_head, xf, "B").astype(np.float32)
                rf.seek((412 + j) * FROZEN_ROW_BYTES)
                rb = rf.read(FROZEN_ROW_BYTES)
                if len(rb) != FROZEN_ROW_BYTES:
                    refuse("wverify_raw_short", f"row={412+j}")
                ref = np.frombuffer(rb, dtype="<f4")
                mx = float(np.max(np.abs(lg.astype(np.float64) - ref.astype(np.float64))))
                ok = mx <= 0.01
                nw42_ok = nw42_ok and ok
                log(f"LOCAL_NW42 pos={pos} xfin_head_B_maxabs={mx:.9g} tol=0.01 pass={1 if ok else 0}")
    else:
        log("LOCAL_NW42_SKIPPED reason=lidonly_no_xfin")
        nw42_ok = True
    if has41:
        for pos in range(3, 7):
            cand = lid_inter.lid_plane(pos, 0)
            tok = R.TEACHER_IDS[pos]
            nat = R.native_emb_row(cw.ctx, tok)
            m1 = R.vec_metrics(nat, cand)
            m2 = R.vec_metrics(cw.ctx.rowcache[pos * 2048:(pos + 1) * 2048], cand)
            log(f"LOCAL_NW43 pos={pos} src=native maxabs={m1['maxabs']:.9g} rms={m1['rms']:.9g}")
            log(f"LOCAL_NW43 pos={pos} src=rowcache maxabs={m2['maxabs']:.9g} rms={m2['rms']:.9g}")
    # comparator + L*
    xfin_exceed = False
    first_layer = None
    comp_lines = 0
    if has41:
        for pos in range(3, 7):
            cand = lid_inter.lid_plane(pos, 0)
            m = R.vec_metrics(cw.semb(pos), cand)
            exc = m["maxabs"] > 1e-3 * m["amax_ref"]
            log(f"LOCAL_WCOMP pos={pos} plane=emb maxabs={m['maxabs']:.9g} rms={m['rms']:.9g} "
                f"cos={m['cos']:.12g} maxref={m['amax_ref']:.9g} exceed={1 if exc else 0}")
            comp_lines += 1
            for L in range(27):
                cand = lid_inter.lid_plane(pos, L + 1)
                m = R.vec_metrics(cw.splane(pos, L, "x2"), cand)
                exc = m["maxabs"] > 1e-3 * m["amax_ref"]
                if exc and first_layer is None:
                    first_layer = L
                log(f"LOCAL_WCOMP pos={pos} plane=x2 layer={L} maxabs={m['maxabs']:.9g} "
                    f"rms={m['rms']:.9g} cos={m['cos']:.12g} maxref={m['amax_ref']:.9g} exceed={1 if exc else 0}")
                comp_lines += 1
    if has42:
        for pos in range(3, 7):
            cand = xfin_inter.xfin_plane(pos)
            m = R.vec_metrics(cw.sxfin(pos), cand)
            exc = m["maxabs"] > 1e-3 * m["amax_ref"]
            xfin_exceed = xfin_exceed or exc
            log(f"LOCAL_WCOMP pos={pos} plane=xfin maxabs={m['maxabs']:.9g} rms={m['rms']:.9g} "
                f"cos={m['cos']:.12g} maxref={m['amax_ref']:.9g} exceed={1 if exc else 0}")
            comp_lines += 1
    if has41:
        for r in range(3):
            for L in range(27):
                cand = lid_inter.lid_row_step0(r, L + 1)
                m = R.vec_metrics(cw.splane(r, L, "x2"), cand)
                log(f"LOCAL_WCTRL pos={r} plane=x2 layer={L} maxabs={m['maxabs']:.9g} "
                    f"rms={m['rms']:.9g} cos={m['cos']:.12g} maxref={m['amax_ref']:.9g}")
                comp_lines += 1
    if not has41:
        lstar = "none_xfin_only"
    elif first_layer is not None:
        lstar = str(first_layer)
    elif xfin_exceed:
        lstar = "27"
    else:
        lstar = "none"
    log(f"LOCAL_WSTAR layer={lstar} xfin_exceed={1 if xfin_exceed else 0} comp_lines={comp_lines}")
    verdict_ok = bool((nw41_ok if has41 else True) and (nw42_ok if has42 else True))
    log(f"LOCAL_WVERIFY variant={variant} verdict={'PASS' if verdict_ok else 'FAIL'} "
        f"nw41={1 if nw41_ok else 0}(has={1 if has41 else 0}) "
        f"nw42={1 if nw42_ok else 0}(has={1 if has42 else 0})")
    return 0 if verdict_ok else 1


W2_NAMES = ["attn_norm", "Qcur_normed", "Kcur_normed", "Qcur", "Kcur", "Vcur",
            "ffn_inp", "ffn_norm", "ffn_gate", "ffn_up", "ffn_swiglu", "ffn_out", "l_out"]
W2_SNAP = {"attn_norm": "xn", "Qcur_normed": "qn", "Kcur_normed": "kn", "Qcur": "q",
           "Kcur": "k", "Vcur": "v", "ffn_inp": "x1", "ffn_norm": "xn2",
           "ffn_gate": "gate", "ffn_up": "up", "ffn_swiglu": "swi", "l_out": "x2"}
W2_WIDTH = {"attn_norm": 2048, "Qcur_normed": 2048, "Kcur_normed": 1024, "Qcur": 2048,
            "Kcur": 1024, "Vcur": 1024, "ffn_inp": 2048, "ffn_norm": 2048,
            "ffn_gate": 6144, "ffn_up": 6144, "ffn_swiglu": 6144, "ffn_out": 2048, "l_out": 2048}


class CbRun:
    def __init__(self, cb_bin, cb_side):
        if not os.path.isfile(cb_bin) or not os.path.isfile(cb_side):
            refuse("cb_missing", f"bin={cb_bin} side={cb_side}")
        self.recs = []
        with open(cb_side) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.recs.append(json.loads(line))
        self.bin_size = os.path.getsize(cb_bin)
        with open(cb_bin, "rb") as f:
            self.blob = f.read()
        if len(self.blob) != self.bin_size:
            refuse("cb_bin_short", cb_bin)
        # offset contiguity
        off = 0
        for r in self.recs:
            if int(r["byte_offset"]) != off:
                refuse("cb_offset_gap", f"got={r['byte_offset']} want={off} name={r.get('name')}")
            off += int(r["nbytes"])
        if off != self.bin_size:
            refuse("cb_size_mismatch", f"sidecar_sum={off} bin={self.bin_size}")

    def plane(self, step, base):
        hits = [r for r in self.recs
                if int(r["decode_step"]) == step and r["name"].rsplit("-", 1)[0] == base]
        if len(hits) != 1:
            refuse("cb_plane_count", f"step={step} base={base} n={len(hits)}")
        r = hits[0]
        n = int(r["nbytes"]) // 4
        return np.frombuffer(self.blob[int(r["byte_offset"]):int(r["byte_offset"]) + int(r["nbytes"])],
                             dtype="<f4").copy(), r


def _stderr_counts(path):
    txt = ""
    if path and os.path.isfile(path):
        with open(path, errors="replace") as f:
            txt = f.read()
    out = {}
    for k in ("banned_gatepar", "banned_down", "banned_limited", "records",
              "dup_qcur2d", "dup_kcur2d", "dup_vcur2d"):
        m = re.search(rf"(?:^| ){k}=(\d+)", txt)
        out[k] = int(m.group(1)) if m else -1
    return out


def do_w2verify(args):
    local_env()
    cw = CtxWrap()
    Lstar = int(args.layer)
    cb = CbRun(args.cb_bin, args.cb_side)
    sc = _stderr_counts(args.stderr)
    # counts
    per = {}
    for r in cb.recs:
        key = (int(r["decode_step"]), r["name"].rsplit("-", 1)[0])
        per[key] = per.get(key, 0) + 1
    count_ok = (len(cb.recs) == 52)
    for step in range(4):
        for base in W2_NAMES:
            if per.get((step, base), 0) != 1:
                count_ok = False
    if Lstar < 27:
        exp_size = 1003520
    else:
        exp_size = 684032
    size_ok = (cb.bin_size == exp_size)
    banned_ok = (sc["banned_gatepar"] == 0 and sc["banned_down"] == 0 and
                 sc["banned_limited"] == 0 and sc["records"] == 52)
    # per-record shape/size sanity vs frozen widths
    shape_ok = True
    for r in cb.recs:
        base = r["name"].rsplit("-", 1)[0]
        if int(r["nbytes"]) != W2_WIDTH[base] * 4:
            shape_ok = False
    log(f"LOCAL_W2COUNT layer={Lstar} records={len(cb.recs)} expected=52 per_name_counts_ok={1 if count_ok else 0} "
        f"bin_size={cb.bin_size} expected_size={exp_size} size_ok={1 if size_ok else 0} "
        f"banned_gatepar={sc['banned_gatepar']} banned_down={sc['banned_down']} "
        f"banned_limited={sc['banned_limited']} dup_qcur2d={sc['dup_qcur2d']} dup_kcur2d={sc['dup_kcur2d']} "
        f"dup_vcur2d={sc['dup_vcur2d']} banned_ok={1 if banned_ok else 0} shape_ok={1 if shape_ok else 0}")
    ok_all = bool(count_ok and size_ok and banned_ok and shape_ok)
    if not ok_all:
        log(f"LOCAL_W2VERIFY verdict=FAIL layer={Lstar}")
        return 1
    for step in range(4):
        pos = step + 3
        for base in W2_NAMES:
            cand, _r = cb.plane(step, base)
            if base == "ffn_out":
                ref = (cw.splane(pos, Lstar, "x2").astype(np.float64) -
                       cw.splane(pos, Lstar, "x1").astype(np.float64))
                m = R.vec_metrics(ref, cand)
                log(f"LOCAL_W2DIAG pos={pos} layer={Lstar} plane=ffn_out_vs_x2minusx1 "
                    f"maxabs={m['maxabs']:.9g} rms={m['rms']:.9g} cos={m['cos']:.12g}")
            else:
                ref = cw.splane(pos, Lstar, W2_SNAP[base])
                m = R.vec_metrics(ref, cand)
                log(f"LOCAL_W2COMP pos={pos} layer={Lstar} plane={base} maxabs={m['maxabs']:.9g} "
                    f"rms={m['rms']:.9g} cos={m['cos']:.12g} maxref={m['amax_ref']:.9g}")
    log(f"LOCAL_W2VERIFY verdict=PASS layer={Lstar}")
    return 0


def do_wm34(args):
    local_env()
    cw = CtxWrap()
    Lstar = int(args.layer)
    cb = CbRun(args.cb_bin, args.cb_side)
    inter = Inter(args.inter, args.base)  # lid source (combined|lidonly)
    norms = cw.norms_native
    # M4(i) norms
    for pos in range(3, 7):
        step = pos - 3
        lid_in = inter.lid_plane(pos, Lstar)
        attn_norm_cb, _ = cb.plane(step, "attn_norm")
        host = R.rmsnorm(lid_in, norms[f"blk.{Lstar}.attn_norm.weight"])
        m = R.vec_metrics(attn_norm_cb, host)
        log(f"LOCAL_M4 pos={pos} layer={Lstar} kind=attn_norm_comp maxabs={m['maxabs']:.9g} "
            f"rms={m['rms']:.9g} cos={m['cos']:.12g} maxref={m['amax_ref']:.9g} "
            f"flag_le_1e3maxref={1 if m['maxabs'] <= 1e-3*m['amax_ref'] else 0}")
        ffn_inp_cb, _ = cb.plane(step, "ffn_inp")
        ffn_norm_cb, _ = cb.plane(step, "ffn_norm")
        host2 = R.rmsnorm(ffn_inp_cb, norms[f"blk.{Lstar}.ffn_norm.weight"])
        m2 = R.vec_metrics(ffn_norm_cb, host2)
        log(f"LOCAL_M4 pos={pos} layer={Lstar} kind=ffn_norm_comp maxabs={m2['maxabs']:.9g} "
            f"rms={m2['rms']:.9g} cos={m2['cos']:.12g} maxref={m2['amax_ref']:.9g} "
            f"flag_le_1e3maxref={1 if m2['maxabs'] <= 1e-3*m2['amax_ref'] else 0}")
    # M4(ii) composite; cache pos0-2 from snapshots (labelled), pos>=3 from cb
    dec_wo = cw.dec_native(f"blk.{Lstar}.attn_output.weight", blocked=True)
    for pos in range(3, 7):
        step = pos - 3
        Kc = []; Vc = []
        for t in range(pos + 1):
            if t <= 2:
                Kc.append(R.kv_store(cw.splane(t, Lstar, "k"), "F16"))
                Vc.append(R.kv_store(cw.splane(t, Lstar, "v"), "F16"))
            else:
                kk, _ = cb.plane(t - 3, "Kcur"); vv, _ = cb.plane(t - 3, "Vcur")
                Kc.append(R.kv_store(kk, "F16")); Vc.append(R.kv_store(vv, "F16"))
        q_cb, _ = cb.plane(step, "Qcur")
        attn_host = R.attention(q_cb, np.stack(Kc), np.stack(Vc))
        pure = R.gemv_pure(dec_wo, attn_host, "B")
        comp = (pure + inter.lid_plane(pos, Lstar).astype(np.float64)).astype(np.float32)
        ffn_inp_cb, _ = cb.plane(step, "ffn_inp")
        m = R.vec_metrics(ffn_inp_cb, comp)
        log(f"LOCAL_M4 pos={pos} layer={Lstar} kind=attn_composite maxabs={m['maxabs']:.9g} "
            f"rms={m['rms']:.9g} cos={m['cos']:.12g} maxref={m['amax_ref']:.9g} "
            f"cache_src=snap_pos0_2+cb_pos3plus flag_le_1e3maxref={1 if m['maxabs'] <= 1e-3*m['amax_ref'] else 0}")
    # M3 paired DOWN replay (L*<=26 only)
    if Lstar <= 26:
        dec_down = cw.dec_native(f"blk.{Lstar}.ffn_down.weight", blocked=True)
        for pos in range(3, 7):
            step = pos - 3
            swi_cb, _ = cb.plane(step, "ffn_swiglu")
            inp_cb, _ = cb.plane(step, "ffn_inp")
            out_cb, _ = cb.plane(step, "l_out")
            pure = R.gemv_pure(dec_down, swi_cb, "B")
            comp = (pure + inp_cb.astype(np.float64)).astype(np.float32)
            m = R.vec_metrics(out_cb, comp)
            log(f"LOCAL_M3 pos={pos} layer={Lstar} kind=down_replay maxabs={m['maxabs']:.9g} "
                f"rms={m['rms']:.9g} cos={m['cos']:.12g} flag_le_0.01={1 if m['maxabs'] <= 0.01 else 0}")
    else:
        log(f"LOCAL_M3 pos=-1 layer={Lstar} kind=down_replay OPEN=batch_question_L27")
    log("LOCAL_WM34 verdict=DONE")
    return 0


# ---------------- W2ALL (additive; fixed in advance) ----------------
# New subcommands only (w2allwtype/w2allunits/w2allcount/w2allnw1p/w2allnw2/
# w2allnw41/w2allreadout). Old functions above are byte-preserved; this block is
# inserted before main and main only gains parser/dispatch lines. Namespace
# LOCAL_W2ALL*; the old verdict namespace is never emitted here.

W2ALL_BIN_SIZE = 1609728
W2ALL_KNOWN_SHA = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
W2ALL_WIDTH = dict(W2_WIDTH)
W2ALL_WIDTH["result_norm"] = 2048
W2ALL_3D_HEADS = {"Qcur_normed": 16, "Kcur_normed": 8, "Qcur": 16, "Kcur": 8, "Vcur": 8}
W2ALL_POST = {"ffn_inp", "ffn_norm", "ffn_gate", "ffn_up", "ffn_swiglu", "ffn_out", "l_out"}
W2ALL_PRE27 = {"attn_norm", "Qcur_normed", "Kcur_normed", "Qcur", "Kcur", "Vcur"}
W2ALL_BANNED_NAMES = {f"{b}-{layer}" for b in ("ffn_gate_par", "ffn_down", "ffn_swiglu_limited")
                      for layer in (0, 27)}
W2ALL_SIDECAR_KEYS = {"decode_prompt", "decode_step", "name", "layer", "base", "ne0", "ne1",
                      "ne2", "ne3", "token_axis", "row_copied", "semantic_pos",
                      "byte_offset", "nbytes"}


def _w2all_expected_tokens(layer, base, step):
    if layer == -1:
        return 1
    if layer == 0:
        return 4 if step == 0 else 1
    if layer == 27:
        if base in W2ALL_POST:
            return 1
        return 4 if step == 0 else 1
    return -1


def _w2all_expected_row(layer, base, step, sem):
    if layer == 0 and step == 0:
        return sem
    if layer == 27 and base in W2ALL_PRE27 and step == 0:
        return 3
    return 0


def _w2all_expected_keys():
    out = []
    for base in W2_NAMES:
        for sem in range(7):
            out.append((0, base, sem, 0 if sem <= 3 else sem - 3))
        for sem in range(3, 7):
            out.append((27, base, sem, sem - 3))
    for sem in range(3, 7):
        out.append((-1, "result_norm", sem, sem - 3))
    return out


def _w2all_pt_pass(m):
    pt = 1e-3 * m["amax_ref"]
    return pt, (1 if (m["maxabs"] <= pt and m["finite"]) else 0)


def _w2all_ratio(num, den):
    # frozen zero rules for ratio_ii / ratio_m3 / D6 group ratio
    if den == 0:
        return 1.0 if num == 0 else float("inf")
    if num == 0:
        return 0.0
    return num / den


def _w2all_q(num, den):
    if den == 0:
        return 0.0 if num == 0 else float("inf")
    return num / den


class CbAll2:
    """W2ALL cb accessor: bin size asserted BEFORE the blob is read."""

    def _build_index(self):
        off = 0
        by_key = {}
        for r in self.recs:
            if int(r["byte_offset"]) != off:
                refuse("w2all_cb_offset_gap",
                       f"got={r['byte_offset']} want={off} name={r.get('name')}")
            off += int(r["nbytes"])
            key = (int(r["layer"]), str(r["base"]), int(r["semantic_pos"]))
            if key in by_key:
                refuse("w2all_cb_dup_key", f"key={key}")
            by_key[key] = r
        self.by_key = by_key
        return off

    def __init__(self, cb_bin, cb_side):
        if not os.path.isfile(cb_bin) or not os.path.isfile(cb_side):
            refuse("w2all_cb_missing", f"bin={cb_bin} side={cb_side}")
        self.bin_size = os.path.getsize(cb_bin)
        if self.bin_size != W2ALL_BIN_SIZE:
            refuse("w2all_cb_size_before_read", f"got={self.bin_size} want={W2ALL_BIN_SIZE}")
        self.recs = []
        with open(cb_side) as f:
            for line in f:
                line = line.strip()
                if line:
                    self.recs.append(json.loads(line))
        off = self._build_index()
        if off != self.bin_size:
            refuse("w2all_cb_size_mismatch", f"sidecar_sum={off} bin={self.bin_size}")
        with open(cb_bin, "rb") as f:
            self.blob = f.read()
        if len(self.blob) != self.bin_size:
            refuse("w2all_cb_bin_short", cb_bin)

    @classmethod
    def from_data(cls, recs, blob):
        obj = cls.__new__(cls)
        obj.recs = list(recs)
        obj.blob = bytes(blob)
        obj.bin_size = len(obj.blob)
        off = obj._build_index()
        if off != obj.bin_size:
            refuse("w2all_cb_size_mismatch", f"sidecar_sum={off} bin={obj.bin_size}")
        return obj

    def plane2(self, layer, base, semantic_pos):
        key = (int(layer), base, int(semantic_pos))
        if key not in self.by_key:
            refuse("w2all_plane2_missing", f"key={key}")
        r = self.by_key[key]
        if int(r["nbytes"]) != W2ALL_WIDTH[base] * 4:
            refuse("w2all_plane2_width", f"key={key} nbytes={r['nbytes']}")
        out = np.frombuffer(self.blob[int(r["byte_offset"]):
                                      int(r["byte_offset"]) + int(r["nbytes"])],
                            dtype="<f4").copy()
        if out.size != W2ALL_WIDTH[base]:
            refuse("w2all_plane2_size", f"key={key} n={out.size}")
        return out, r


def _w2all_stderr_lines(path):
    if not path or not os.path.isfile(path):
        return []
    with open(path, errors="replace") as f:
        return f.read().splitlines()


def _w2all_token_int(text, token):
    m = re.search(rf"(?:^| ){re.escape(token)}=(-?\d+)", text)
    return int(m.group(1)) if m else None


def _w2all_stderr_tokens(path):
    """Canonical W2ALL stderr token bundle (None fields when missing)."""
    lines = _w2all_stderr_lines(path)
    text = "\n".join(lines)
    banned_lines = [ln for ln in lines if ln.startswith("WIT_CB_BANNED ")]
    counts_lines = [ln for ln in lines if ln.startswith("WIT_CB dup_qcur2d=")]
    online_lines = [ln for ln in lines if ln.startswith("W2ALL_ONLINE_SHA256 ")]
    out = {"banned_n": len(banned_lines), "counts_n": len(counts_lines),
           "online_n": len(online_lines),
           "census": sum(1 for ln in lines if "repack tensor" in ln),
           "pins_ok": all(tok in text for tok in
                          ("n_vocab=151936", "n_prompts=256", "threads=4", "n_ctx_actual=512"))}
    for tok in ("gatepar_l0", "gatepar_l27", "down_l0", "down_l27", "limited_l0",
                "limited_l27", "dup_qcur2d", "dup_kcur2d", "dup_vcur2d", "records",
                "rows", "bytes"):
        out[tok] = _w2all_token_int(text, tok)
    m = re.search(r"W2ALL_ONLINE_SHA256 sha256=([0-9a-f]{64})", text)
    out["online_sha"] = m.group(1) if m else ""
    return out


def do_w2allwtype():
    local_env()
    cw = CtxWrap()
    dec = cw.dec_native("blk.0.ffn_down.weight", blocked=False)
    R.make_blocked(dec, need_f64=True)
    wt = dec["wtype"]
    if wt not in ("q40", "q41", "q6k"):
        raise R.ToolFail(f"w2all_m3_wtype={wt}")
    log(f"LOCAL_W2ALLM3WTYPE wtype={wt} R={dec['R']} K={dec['K']} need_f64=1 "
        f"has_codes_b_f64={1 if 'codes_b_f64' in dec else 0}")
    log("LOCAL_W2ALLWTYPE verdict=PASS")
    return 0


def do_w2allunits():
    local_env()
    # python hasher known-vector + multi-update equivalence (in-memory only)
    h1 = hashlib.sha256(b"abc").hexdigest()
    if len(W2ALL_KNOWN_SHA) != 64 or h1 != W2ALL_KNOWN_SHA:
        raise R.ToolFail(f"w2all_hash_known got={h1} want={W2ALL_KNOWN_SHA}")
    log(f"LOCAL_W2ALLUNIT name=hash_known_vector ok=1 sha256={h1}")
    buf = bytes(((i * 31 + 7) & 0xFF) for i in range(607744))
    one = hashlib.sha256(buf).hexdigest()
    hh = hashlib.sha256()
    for off in range(0, len(buf), 4096):
        hh.update(buf[off:off + 4096])
    if hh.hexdigest() != one:
        raise R.ToolFail("w2all_hash_multi_mismatch")
    log(f"LOCAL_W2ALLUNIT name=hash_multi_update ok=1 sha256={one}")
    # shape-table synthetic unit (in-memory sidecar/blob; no files, no capture)
    keys = _w2all_expected_keys()
    if len(keys) != 147 or len(set(keys)) != 147:
        raise R.ToolFail(f"w2all_shape_keys n={len(keys)} uniq={len(set(keys))}")
    samples = [((0, "Qcur", 2, 0), 4, 2), ((0, "Vcur", 0, 0), 4, 0),
               ((0, "l_out", 6, 3), 1, 0), ((27, "attn_norm", 3, 0), 4, 3),
               ((27, "Qcur", 3, 0), 4, 3), ((27, "ffn_inp", 3, 0), 1, 0),
               ((27, "l_out", 6, 3), 1, 0), ((-1, "result_norm", 3, 0), 1, 0),
               ((-1, "result_norm", 6, 3), 1, 0)]
    for (layer, base, sem, step), tok, row in samples:
        if _w2all_expected_tokens(layer, base, step) != tok:
            raise R.ToolFail(f"w2all_shape_tokens {(layer, base, sem, step)}")
        if _w2all_expected_row(layer, base, step, sem) != row:
            raise R.ToolFail(f"w2all_shape_row {(layer, base, sem, step)}")
    recs = []
    off = 0
    for (layer, base, sem, step) in keys:
        width = W2ALL_WIDTH[base]
        tokens = _w2all_expected_tokens(layer, base, step)
        if base in W2ALL_3D_HEADS:
            ne0, ne1, ne2, ne3, taxon = 128, W2ALL_3D_HEADS[base], tokens, 1, "ne2"
        else:
            ne0, ne1, ne2, ne3, taxon = width, tokens, 1, 1, "ne1"
        recs.append({"decode_prompt": 103, "decode_step": step,
                     "name": "result_norm" if layer == -1 else f"{base}-{layer}",
                     "layer": layer, "base": base, "ne0": ne0, "ne1": ne1,
                     "ne2": ne2, "ne3": ne3, "token_axis": taxon,
                     "row_copied": _w2all_expected_row(layer, base, step, sem),
                     "semantic_pos": sem, "byte_offset": off, "nbytes": width * 4})
        off += width * 4
    if off != W2ALL_BIN_SIZE:
        raise R.ToolFail(f"w2all_shape_bin_size off={off} want={W2ALL_BIN_SIZE}")
    vals = np.arange(W2ALL_BIN_SIZE // 4, dtype=np.float32)
    cb = CbAll2.from_data(recs, vals.tobytes())
    for (layer, base, sem, step) in [(0, "attn_norm", 0, 0), (0, "Qcur", 3, 0),
                                     (27, "ffn_gate", 3, 0), (27, "Vcur", 6, 3),
                                     (-1, "result_norm", 6, 3)]:
        plane, r = cb.plane2(layer, base, sem)
        want = vals[int(r["byte_offset"]) // 4: int(r["byte_offset"]) // 4 + plane.size]
        if plane.size != W2ALL_WIDTH[base] or not np.array_equal(plane, want):
            raise R.ToolFail(f"w2all_shape_plane2 {(layer, base, sem)}")
    try:
        cb.plane2(27, "l_out", 0)
        raise R.ToolFail("w2all_shape_missing_key_accepted")
    except Refuse:
        pass
    dup_recs = list(recs) + [dict(recs[0], byte_offset=off)]
    try:
        CbAll2.from_data(dup_recs, vals.tobytes())
        raise R.ToolFail("w2all_shape_dup_key_accepted")
    except Refuse:
        pass
    log("LOCAL_W2ALLUNIT name=shape_table_synthetic ok=1 "
        f"keys={len(keys)} bin_size={off} plane2_samples=5 missing_refused=1 dup_refused=1")
    sentinel_m2()
    log("LOCAL_W2ALLUNITS verdict=PASS")
    return 0


def do_w2allcount(args):
    local_env()
    fails = []
    recs = []
    if os.path.isfile(args.cb_side):
        try:
            with open(args.cb_side) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        recs.append(json.loads(line))
        except Exception as exc:
            fails.append(f"sidecar_parse:{exc!r}")
    else:
        fails.append("sidecar_missing")
    bin_size = os.path.getsize(args.cb_bin) if os.path.isfile(args.cb_bin) else -1
    size_ok = (bin_size == W2ALL_BIN_SIZE)
    if not size_ok:
        fails.append(f"bin_size:{bin_size}")
    expected = {}
    for (layer, base, sem, step) in _w2all_expected_keys():
        expected[(layer, base, sem)] = step
    seen = {}
    offsets_ok = True
    shapes_ok = True
    off = 0
    for r in recs:
        try:
            key = (int(r["layer"]), str(r["base"]), int(r["semantic_pos"]))
            step = int(r["decode_step"])
            layer, base, sem = key
        except Exception:
            offsets_ok = False
            shapes_ok = False
            fails.append("rec_fields")
            continue
        if key in seen:
            fails.append(f"dupkey:{key}")
        seen[key] = r
        if int(r.get("byte_offset", -1)) != off:
            offsets_ok = False
            fails.append(f"offset:{key}")
        off += int(r.get("nbytes", 0))
        good = True
        if set(r.keys()) != W2ALL_SIDECAR_KEYS:
            good = False
        if base not in W2ALL_WIDTH:
            good = False
        else:
            if int(r.get("nbytes", -1)) != W2ALL_WIDTH[base] * 4:
                good = False
            if int(r.get("decode_prompt", -1)) != 103:
                good = False
            want_name = "result_norm" if layer == -1 else f"{base}-{layer}"
            if str(r.get("name")) != want_name:
                good = False
            if key not in expected or expected[key] != step or not (0 <= step <= 3):
                good = False
            else:
                tokens = _w2all_expected_tokens(layer, base, step)
                if str(r.get("token_axis")) != ("ne2" if base in W2ALL_3D_HEADS else "ne1"):
                    good = False
                if base in W2ALL_3D_HEADS:
                    want_ne = (128, W2ALL_3D_HEADS[base], tokens, 1)
                else:
                    want_ne = (W2ALL_WIDTH[base], tokens, 1, 1)
                got_ne = (int(r.get("ne0", -1)), int(r.get("ne1", -1)),
                          int(r.get("ne2", -1)), int(r.get("ne3", -1)))
                if got_ne != want_ne:
                    good = False
                if int(r.get("row_copied", -1)) != _w2all_expected_row(layer, base, step, sem):
                    good = False
        if not good:
            shapes_ok = False
            fails.append(f"shape:{key}")
    if off != bin_size:
        offsets_ok = False
        fails.append(f"offset_sum:{off}vs{bin_size}")
    keys_ok = (len(recs) == 147 and set(seen.keys()) == set(expected.keys())
               and len(seen) == len(recs))
    if not keys_ok:
        fails.append(f"keys:recs={len(recs)}seen={len(seen)}expected={len(expected)}")
    tok = _w2all_stderr_tokens(args.stderr)
    banned_toks = ("gatepar_l0", "gatepar_l27", "down_l0", "down_l27", "limited_l0", "limited_l27")
    banned_ok = (tok["banned_n"] == 1 and all(tok[t] == 0 for t in banned_toks))
    dup_ok = (tok["counts_n"] == 1 and tok["dup_qcur2d"] == 16 and tok["dup_kcur2d"] == 16
              and tok["dup_vcur2d"] == 8 and tok["records"] == 147)
    banned_records = sum(1 for r in recs if str(r.get("name")) in W2ALL_BANNED_NAMES)
    banned_records_ok = (banned_records == 0)
    if not banned_ok:
        fails.append("banned_tokens")
    if not dup_ok:
        fails.append("dup_tokens")
    if not banned_records_ok:
        fails.append(f"banned_records:{banned_records}")
    finite_ok = 0
    finite_checked = 0
    if size_ok and offsets_ok and os.path.isfile(args.cb_bin):
        finite_checked = 1
        finite_ok = 1
        with open(args.cb_bin, "rb") as f:
            blob = f.read()
        if len(blob) != bin_size:
            finite_ok = 0
            fails.append("blob_short_after_size_assert")
        else:
            for r in recs:
                seg = np.frombuffer(blob[int(r["byte_offset"]):
                                          int(r["byte_offset"]) + int(r["nbytes"])], dtype="<f4")
                if not bool(np.all(np.isfinite(seg))):
                    finite_ok = 0
                    fails.append(f"nonfinite:{r.get('name')}")
                    break
    pass_all = bool(size_ok and keys_ok and offsets_ok and shapes_ok and banned_ok
                    and dup_ok and banned_records_ok and finite_ok == 1 and not fails)
    log(f"LOCAL_W2ALLCOUNT records={len(recs)} bin_size={bin_size} "
        f"expected_records=147 expected_size={W2ALL_BIN_SIZE} size_ok={1 if size_ok else 0} "
        f"keys_ok={1 if keys_ok else 0} offsets_ok={1 if offsets_ok else 0} "
        f"shapes_ok={1 if shapes_ok else 0} banned_ok={1 if banned_ok else 0} "
        f"banned_records={banned_records} dup_ok={1 if dup_ok else 0} "
        f"dup_qcur2d={tok['dup_qcur2d']} dup_kcur2d={tok['dup_kcur2d']} "
        f"dup_vcur2d={tok['dup_vcur2d']} finite_ok={finite_ok} finite_checked={finite_checked} "
        f"verdict={'PASS' if pass_all else 'FAIL'}")
    for item in fails[:20]:
        log(f"LOCAL_W2ALLCOUNTFAIL item={item}")
    if len(fails) > 20:
        log(f"LOCAL_W2ALLCOUNTFAIL item=truncated_total={len(fails)}")
    return 0 if pass_all else 1


def do_w2allnw1p(args):
    local_env()
    idx_path = os.path.join(R.W12_DIR, "consumer_index.jsonl")
    pin_want = {name: sha for (name, _p, sha, _s) in R.PINS}["w12_index"]
    index_ok = bool(os.path.isfile(idx_path) and sha256_file(idx_path) == pin_want)
    row_sha = {}
    if index_ok:
        try:
            with open(idx_path) as f:
                for line in f:
                    if line.strip():
                        row = json.loads(line)
                        row_sha[int(row["row_index"])] = row["logits_sha256"]
        except Exception:
            index_ok = False
    if sorted(row_sha.keys()) != list(range(1024)):
        index_ok = False
    for r in (412, 413, 414, 415):
        if row_sha.get(r) != R.W12_ROW_SHA[r]:
            index_ok = False
    jsize = os.path.getsize(args.jsonl) if os.path.isfile(args.jsonl) else -1
    jsha = sha256_file(args.jsonl) if os.path.isfile(args.jsonl) else ""
    jsonl_ok = (jsize == 1344920 and jsha == FROZEN_JSONL_SHA)
    got_rows = []
    if os.path.isfile(args.jsonl):
        try:
            with open(args.jsonl) as f:
                for line in f:
                    if not line.strip():
                        continue
                    obj = json.loads(line)
                    for st in obj["steps"]:
                        got_rows.append(st["logits_sha256"])
        except Exception:
            got_rows = []
    rows_bad = []
    rows_ok = 0
    if index_ok and len(got_rows) == 1024:
        for i in range(1024):
            if got_rows[i] == row_sha[i]:
                rows_ok += 1
            else:
                rows_bad.append(i)
    probe_size = os.path.getsize(args.probe_rows) if os.path.isfile(args.probe_rows) else -1
    probe_ok = (probe_size == 2430976)
    if probe_ok:
        with open(args.probe_rows, "rb") as f:
            blob = f.read(probe_size + 1)
        if len(blob) != probe_size:
            probe_ok = False
        else:
            for j in range(4):
                seg = blob[j * FROZEN_ROW_BYTES:(j + 1) * FROZEN_ROW_BYTES]
                if hashlib.sha256(seg).hexdigest() != R.W12_ROW_SHA[412 + j]:
                    probe_ok = False
    tok = _w2all_stderr_tokens(args.stderr)
    online_ok = (tok["online_n"] == 1 and tok["online_sha"] == FROZEN_RAW_SHA
                 and tok["rows"] == 1024 and tok["bytes"] == 622329856)
    stderr_ok = bool(tok["pins_ok"] and tok["census"] == 194)
    ok = bool(index_ok and jsonl_ok and rows_ok == 1024 and probe_ok and online_ok and stderr_ok)
    log(f"LOCAL_W2ALLNW1 label={args.label} jsonl_sha={jsha} jsonl_ok={1 if jsonl_ok else 0} "
        f"jsonl_size={jsize} online_sha={tok['online_sha']} online_ok={1 if online_ok else 0} "
        f"online_rows={tok['rows']} online_bytes={tok['bytes']} "
        f"rows_ok={rows_ok}/1024 rows_bad_first={rows_bad[:5]} "
        f"probe_ok={1 if probe_ok else 0} probe_size={probe_size} "
        f"index_ok={1 if index_ok else 0} stderr_pins_ok={1 if tok['pins_ok'] else 0} "
        f"census={tok['census']} verdict={'PASS' if ok else 'FAIL'}")
    return 0 if ok else 1


def do_w2allnw2(args):
    local_env()
    pairs = [("jsonl", args.jsonl1, args.jsonl2), ("inter", args.inter1, args.inter2),
             ("cb_bin", args.cb_bin1, args.cb_bin2), ("cb_side", args.cb_side1, args.cb_side2),
             ("probe_rows", args.probe1, args.probe2)]
    all_ok = True
    for name, p1, p2 in pairs:
        s1 = os.path.getsize(p1) if os.path.isfile(p1) else -1
        s2 = os.path.getsize(p2) if os.path.isfile(p2) else -1
        h1 = sha256_file(p1) if os.path.isfile(p1) else ""
        h2 = sha256_file(p2) if os.path.isfile(p2) else ""
        equal = bool(s1 == s2 and s1 > 0 and h1 == h2 and h1 != "")
        all_ok = all_ok and equal
        log(f"LOCAL_W2ALLNW2FILE name={name} size1={s1} size2={s2} sha1={h1} sha2={h2} "
            f"equal={1 if equal else 0}")
    t1 = _w2all_stderr_tokens(args.stderr1)
    t2 = _w2all_stderr_tokens(args.stderr2)
    keys = ("banned_n", "counts_n", "online_n", "gatepar_l0", "gatepar_l27", "down_l0",
            "down_l27", "limited_l0", "limited_l27", "dup_qcur2d", "dup_kcur2d",
            "dup_vcur2d", "records", "online_sha", "rows", "bytes", "census", "pins_ok")
    tok_equal = all(t1.get(k) == t2.get(k) for k in keys) and t1.get("online_n") == 1
    all_ok = all_ok and tok_equal
    log(f"LOCAL_W2ALLNW2 stderr_tokens_equal={1 if tok_equal else 0} "
        f"online_sha1={t1.get('online_sha','')} online_sha2={t2.get('online_sha','')} "
        f"verdict={'PASS' if all_ok else 'FAIL'}")
    return 0 if all_ok else 1


def do_w2allnw41(args):
    local_env()
    cw = CtxWrap()
    inter = Inter(args.inter, "lidonly")
    cb = CbAll2(args.cb_bin, args.cb_side)
    nw41_ok = True
    for r in range(4):
        snapr = snap_congener(cw, r, 27)
        rows = [inter.lid_row_step0(c, 27) for c in range(4)]
        am, ms = _row_argmin(rows, snapr)
        ok = (am == r)
        nw41_ok = nw41_ok and ok
        log(f"LOCAL_W2ALLNW41 pos={r} lid=27 closest_row={am} "
            f"maxabs={','.join(f'{v:.9g}' for v in ms)} pass={1 if ok else 0}")
    probe_size = os.path.getsize(args.probe_rows) if os.path.isfile(args.probe_rows) else -1
    dec_head = cw.dec_native("token_embd.weight", blocked=False)
    nw42_ok = (probe_size == 2430976)
    if nw42_ok:
        with open(args.probe_rows, "rb") as pf:
            for j, pos in enumerate((3, 4, 5, 6)):
                xf, _r = cb.plane2(-1, "result_norm", pos)
                lg = R.gemv_pure(dec_head, xf, "B").astype(np.float32)
                pf.seek(j * FROZEN_ROW_BYTES)
                rawb = pf.read(FROZEN_ROW_BYTES)
                sha_ok = (len(rawb) == FROZEN_ROW_BYTES
                          and hashlib.sha256(rawb).hexdigest() == R.W12_ROW_SHA[412 + j])
                if len(rawb) != FROZEN_ROW_BYTES:
                    nw42_ok = False
                    log(f"LOCAL_W2ALLNW42 pos={pos} row={412+j} head_maxabs=-1 tol=0.01 "
                        f"head_ok=0 sha_ok=0 pass=0")
                    continue
                ref = np.frombuffer(rawb, dtype="<f4")
                mx = float(np.max(np.abs(lg.astype(np.float64) - ref.astype(np.float64))))
                head_ok = (mx <= 0.01)
                ok = bool(head_ok and sha_ok)
                nw42_ok = nw42_ok and ok
                log(f"LOCAL_W2ALLNW42 pos={pos} row={412+j} head_maxabs={mx:.9g} tol=0.01 "
                    f"head_ok={1 if head_ok else 0} sha_ok={1 if sha_ok else 0} pass={1 if ok else 0}")
    else:
        for j, pos in enumerate((3, 4, 5, 6)):
            log(f"LOCAL_W2ALLNW42 pos={pos} row={412+j} head_maxabs=-1 tol=0.01 "
                f"head_ok=0 sha_ok=0 pass=0 probe_size={probe_size}")
    for pos in range(3, 7):
        cand = inter.lid_plane(pos, 0)
        tok = R.TEACHER_IDS[pos]
        nat = R.native_emb_row(cw.ctx, tok)
        m1 = R.vec_metrics(nat, cand)
        m2 = R.vec_metrics(cw.ctx.rowcache[pos * 2048:(pos + 1) * 2048], cand)
        log(f"LOCAL_W2ALLLID0 pos={pos} src=native maxabs={m1['maxabs']:.9g} rms={m1['rms']:.9g}")
        log(f"LOCAL_W2ALLLID0 pos={pos} src=rowcache maxabs={m2['maxabs']:.9g} rms={m2['rms']:.9g}")
    verdict_ok = bool(nw41_ok and nw42_ok)
    log(f"LOCAL_W2ALLNW41NW42 nw41_ok={1 if nw41_ok else 0} nw42_ok={1 if nw42_ok else 0} "
        f"verdict={'PASS' if verdict_ok else 'FAIL'} probe_size={probe_size}")
    return 0 if verdict_ok else 1


def do_w2allreadout(args):
    local_env()
    cw = CtxWrap()
    inter = Inter(args.inter, "lidonly")
    cb = CbAll2(args.cb_bin, args.cb_side)
    norms = cw.norms_native
    counter = {"comp": 0}

    def emit_comp(domain, pos, layer, plane, ref, cand):
        m = R.vec_metrics(ref, cand)
        pt, pas = _w2all_pt_pass(m)
        counter["comp"] += 1
        log(f"LOCAL_W2ALLCOMP domain={domain} pos={pos} layer={layer} plane={plane} "
            f"maxabs={m['maxabs']:.9g} rms={m['rms']:.9g} cos={m['cos']:.12g} "
            f"maxref={m['amax_ref']:.9g} pt={pt:.9g} pass_pt={pas} "
            f"exceed={1 - pas} finite={1 if m['finite'] else 0}")
        return m, pt, pas

    lid_pass = {}
    for pos in range(3, 7):
        emit_comp("lid", pos, 0, "emb", cw.semb(pos), inter.lid_plane(pos, 0))
        for L in range(27):
            _m, _pt, pas = emit_comp("lid", pos, L, "x2", cw.splane(pos, L, "x2"),
                                     inter.lid_plane(pos, L + 1))
            lid_pass[(L, pos)] = pas
    for r in range(3):
        for L in range(27):
            emit_comp("lidctrl", r, L, "x2", cw.splane(r, L, "x2"),
                      inter.lid_row_step0(r, L + 1))
    cb0_pass = {}
    cb0_cos = {}
    for pos in range(7):
        for base in W2_NAMES:
            cand, _r = cb.plane2(0, base, pos)
            if base == "ffn_out":
                ref = (cw.splane(pos, 0, "x2").astype(np.float64)
                       - cw.splane(pos, 0, "x1").astype(np.float64))
                m, _pt, pas = emit_comp("cb0", pos, 0, "ffn_out_diag", ref, cand)
            else:
                m, _pt, pas = emit_comp("cb0", pos, 0, base,
                                        cw.splane(pos, 0, W2_SNAP[base]), cand)
            cb0_pass[(base, pos)] = pas
            cb0_cos[(base, pos)] = m["cos"]
    for pos in range(3, 7):
        for base in W2_NAMES:
            cand, _r = cb.plane2(27, base, pos)
            if base == "ffn_out":
                ref = (cw.splane(pos, 27, "x2").astype(np.float64)
                       - cw.splane(pos, 27, "x1").astype(np.float64))
                emit_comp("cb27", pos, 27, "ffn_out_diag", ref, cand)
            else:
                emit_comp("cb27", pos, 27, base, cw.splane(pos, 27, W2_SNAP[base]), cand)
    for pos in range(3, 7):
        cand, _r = cb.plane2(-1, "result_norm", pos)
        emit_comp("rn", pos, -1, "result_norm", cw.sxfin(pos), cand)
    # M4(i) norms (14 lines; wm34 orientation extended to pos0-6)
    m4i_pass = {}
    for pos in range(7):
        lid_in = inter.lid_plane(pos, 0)
        attn_cb, _r = cb.plane2(0, "attn_norm", pos)
        host = R.rmsnorm(lid_in, norms["blk.0.attn_norm.weight"])
        m = R.vec_metrics(attn_cb, host)
        pt, pas = _w2all_pt_pass(m)
        m4i_pass[(pos, "attn_norm_comp")] = pas
        log(f"LOCAL_M4I pos={pos} kind=attn_norm_comp arm=host_rmsnorm maxabs={m['maxabs']:.9g} "
            f"rms={m['rms']:.9g} cos={m['cos']:.12g} maxref={m['amax_ref']:.9g} pt={pt:.9g} "
            f"q={_w2all_q(m['maxabs'], pt):.9g} pass_pt={pas} finite={1 if m['finite'] else 0}")
        ffn_inp_cb, _r = cb.plane2(0, "ffn_inp", pos)
        ffn_norm_cb, _r = cb.plane2(0, "ffn_norm", pos)
        host2 = R.rmsnorm(ffn_inp_cb, norms["blk.0.ffn_norm.weight"])
        m2 = R.vec_metrics(ffn_norm_cb, host2)
        pt2, pas2 = _w2all_pt_pass(m2)
        m4i_pass[(pos, "ffn_norm_comp")] = pas2
        log(f"LOCAL_M4I pos={pos} kind=ffn_norm_comp arm=host_rmsnorm maxabs={m2['maxabs']:.9g} "
            f"rms={m2['rms']:.9g} cos={m2['cos']:.12g} maxref={m2['amax_ref']:.9g} pt={pt2:.9g} "
            f"q={_w2all_q(m2['maxabs'], pt2):.9g} pass_pt={pas2} finite={1 if m2['finite'] else 0}")
    # W2ALL_M4II_BEGIN
    dec_wo = cw.dec_native("blk.0.attn_output.weight", blocked=True)
    m4ii_maxabs = {}
    m4ii_pass = {}
    for pos in range(7):
        ref_ffn, _r = cb.plane2(0, "ffn_inp", pos)
        for arm in ("F16", "BF16"):
            Kc = []
            Vc = []
            for t in range(pos + 1):
                kk, _rk = cb.plane2(0, "Kcur", t)
                vv, _rv = cb.plane2(0, "Vcur", t)
                Kc.append(R.kv_store(kk, arm))
                Vc.append(R.kv_store(vv, arm))
            q_cb, _rq = cb.plane2(0, "Qcur", pos)
            attn_host = R.attention(q_cb, np.stack(Kc), np.stack(Vc))
            pure = R.gemv_pure(dec_wo, attn_host, "B")
            comp = (pure + inter.lid_plane(pos, 0).astype(np.float64)).astype(np.float32)
            m = R.vec_metrics(ref_ffn, comp)
            pt, pas = _w2all_pt_pass(m)
            m4ii_maxabs[(pos, arm)] = m["maxabs"]
            m4ii_pass[(pos, arm)] = pas
            log(f"LOCAL_M4II pos={pos} arm={arm} maxabs={m['maxabs']:.9g} rms={m['rms']:.9g} "
                f"cos={m['cos']:.12g} maxref={m['amax_ref']:.9g} pt={pt:.9g} "
                f"qii={_w2all_q(m['maxabs'], pt):.9g} pass_pt={pas} "
                f"finite={1 if m['finite'] else 0} cache_src=cb_L0_cpuonly_pos0_p")
    # W2ALL_M4II_END
    # M3 DOWN replay, 3 arms x pos0-6 (B/G/F; need_f64=True freeze)
    dec = cw.dec_native("blk.0.ffn_down.weight", blocked=False)
    R.make_blocked(dec, need_f64=True)
    if dec["wtype"] not in ("q40", "q41", "q6k"):
        raise R.ToolFail(f"w2all_m3_wtype={dec['wtype']}")
    m3_maxabs = {}
    m3_pass = {}
    m3_pt = {}
    m3_q = {}
    for pos in range(7):
        swi_cb, _r = cb.plane2(0, "ffn_swiglu", pos)
        inp_cb, _r = cb.plane2(0, "ffn_inp", pos)
        out_cb, _r = cb.plane2(0, "l_out", pos)
        e_swi = R.vec_metrics(cw.splane(pos, 0, "swi"), swi_cb)["maxabs"]
        e_x2 = R.vec_metrics(cw.splane(pos, 0, "x2"), out_cb)["maxabs"]
        for mode in ("B", "G", "F"):
            assert mode in ("B", "G", "F")
            pure = R.gemv_pure(dec, swi_cb, mode)
            comp = (pure + inp_cb.astype(np.float64)).astype(np.float32)
            m = R.vec_metrics(out_cb, comp)
            pt, pas = _w2all_pt_pass(m)
            legacy = 1 if m["maxabs"] <= 0.01 else 0
            qm3 = _w2all_q(m["maxabs"], pt)
            m3_maxabs[(pos, mode)] = m["maxabs"]
            m3_pass[(pos, mode)] = pas
            m3_pt[pos] = pt
            m3_q[(pos, mode)] = qm3
            log(f"LOCAL_M3 pos={pos} arm={mode} wtype={dec['wtype']} R={dec['R']} K={dec['K']} "
                f"maxabs={m['maxabs']:.9g} rms={m['rms']:.9g} cos={m['cos']:.12g} "
                f"maxref={m['amax_ref']:.9g} pt={pt:.9g} qm3={qm3:.9g} pass_pt={pas} "
                f"finite={1 if m['finite'] else 0} legacy_abs01={legacy} "
                f"e_swi={e_swi:.9g} e_x2={e_x2:.9g}")
    # D-patterns (descriptive only; exact predicates fixed in advance)
    qkv5 = ["Qcur_normed", "Kcur_normed", "Qcur", "Kcur", "Vcur"]
    d0_cands = [(cb0_cos[(b, p)], b, p) for b in qkv5 for p in range(7)
                if cb0_cos[(b, p)] < 0.999]
    if d0_cands:
        cmin, bmin, pmin = min(d0_cands)
        log(f"LOCAL_W2ALLD pattern=D0 fired=1 detail=argmin_base={bmin} argmin_pos={pmin} "
            f"argmin_cos={cmin:.12g} n_below={len(d0_cands)}")
    else:
        cmin_all = min(cb0_cos[(b, p)] for b in qkv5 for p in range(7))
        log(f"LOCAL_W2ALLD pattern=D0 fired=0 detail=min_cos={cmin_all:.12g}")
    d1_poss = [p for p in range(7)
               if not m4i_pass[(p, "attn_norm_comp")] and m4i_pass[(p, "ffn_norm_comp")]]
    log(f"LOCAL_W2ALLD pattern=D1 fired={1 if d1_poss else 0} detail=poss={d1_poss}")
    ratio_ii = {p: _w2all_ratio(m4ii_maxabs[(p, "BF16")], m4ii_maxabs[(p, "F16")])
                for p in range(7)}
    d2 = all(m4ii_pass[(p, "F16")] for p in range(7)) and all(ratio_ii[p] >= 10 for p in range(7))
    log(f"LOCAL_W2ALLD pattern=D2 fired={1 if d2 else 0} "
        f"detail=allF16pass={1 if all(m4ii_pass[(p, 'F16')] for p in range(7)) else 0} "
        f"ratio_ii_min={min(ratio_ii.values()):.9g}")
    pstar = None
    for p in range(7):
        if not m4ii_pass[(p, "F16")]:
            pstar = p
            break
    if pstar is None:
        log("LOCAL_W2ALLD pattern=D3 fired=0 detail=pstar=NONE")
        log("LOCAL_W2ALLD pattern=D4 fired=0 detail=pstar=NONE")
    else:
        log(f"LOCAL_W2ALLD pattern=D3 fired={1 if ratio_ii[pstar] >= 10 else 0} "
            f"detail=pstar={pstar} ratio_ii_pstar={ratio_ii[pstar]:.9g}")
        log(f"LOCAL_W2ALLD pattern=D4 fired={1 if ratio_ii[pstar] < 3 else 0} "
            f"detail=pstar={pstar} ratio_ii_pstar={ratio_ii[pstar]:.9g}")
    ratio_m3 = {p: _w2all_ratio(m3_maxabs[(p, "G")], m3_maxabs[(p, "B")]) for p in range(7)}
    d5 = all(m3_pass[(p, "B")] for p in range(7)) and all(ratio_m3[p] >= 10 for p in range(7))
    log(f"LOCAL_W2ALLD pattern=D5 fired={1 if d5 else 0} "
        f"detail=allBpass={1 if all(m3_pass[(p, 'B')] for p in range(7)) else 0} "
        f"ratio_m3_min={min(ratio_m3.values()):.9g}")
    batch_max_q = max(m3_q[(p, "B")] for p in range(0, 4))
    single_ok = all(m3_q[(p, "B")] <= 1 for p in range(4, 7))
    grp_ratio = _w2all_ratio(max(m3_maxabs[(p, "B")] for p in range(0, 4)),
                             max(m3_maxabs[(p, "B")] for p in range(4, 7)))
    d6 = bool(batch_max_q > 1 and single_ok and grp_ratio >= 10)
    log(f"LOCAL_W2ALLD pattern=D6 fired={1 if d6 else 0} detail=batch_max_qm3B={batch_max_q:.9g} "
        f"single_all_le1={1 if single_ok else 0} group_ratio={grp_ratio:.9g}")
    logs_d7 = [p for p in range(7) if not m3_pass[(p, "F")]]
    log(f"LOCAL_W2ALLD pattern=D7 fired={1 if logs_d7 else 0} detail=poss={logs_d7}")
    l_lid = None
    for L in range(27):
        if any(not lid_pass[(L, p)] for p in range(3, 7)):
            l_lid = L
            break
    clean_l0 = bool(all(m4i_pass[(p, "attn_norm_comp")] for p in range(7))
                    and all(m4i_pass[(p, "ffn_norm_comp")] for p in range(7))
                    and all(m4ii_pass[(p, "F16")] for p in range(7))
                    and all(m3_pass[(p, "B")] for p in range(7))
                    and all(m3_pass[(p, "F")] for p in range(7)))
    d8 = bool(clean_l0 and l_lid is not None and l_lid >= 1)
    l_lid_str = str(l_lid) if l_lid is not None else "NONE"
    log(f"LOCAL_W2ALLD pattern=D8 fired={1 if d8 else 0} detail=clean_L0={1 if clean_l0 else 0} "
        f"L_lid={l_lid_str}")
    d9_plane = None
    d9_pos = None
    for base in W2_NAMES:
        bad = [p for p in range(7) if not cb0_pass[(base, p)]]
        if bad:
            d9_plane = base
            d9_pos = min(bad)
            break
    if d9_plane is None:
        log("LOCAL_W2ALLD pattern=D9 fired=0 detail=plane=NONE")
    else:
        log(f"LOCAL_W2ALLD pattern=D9 fired=1 detail=plane={d9_plane} first_pos={d9_pos}")
    log(f"LOCAL_W2ALLREADOUT verdict=DONE comp_lines={counter['comp']} m4i_lines=14 "
        f"m4ii_lines=14 m3_lines=21")
    return 0


# ---------------- main ----------------

def do_smoke():
    local_env()
    a = np.array([[1, 2], [3, 4]], dtype=np.float32)
    if not np.array_equal(a @ a, np.array([[7, 10], [15, 22]], dtype=np.float32)):
        refuse("smoke_matmul", "mismatch")
    log("LOCALPROBE_SMOKE verdict=PASS")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("smoke")
    sub.add_parser("unit")
    sub.add_parser("m1")
    sub.add_parser("k")
    sub.add_parser("kc")
    sub.add_parser("b")
    pw = sub.add_parser("wnw1")
    pw.add_argument("--jsonl", required=True)
    pw.add_argument("--raw", required=True)
    pw.add_argument("--label", default="run")
    pv = sub.add_parser("wverify")
    pv.add_argument("--variant", required=True, choices=["combined", "lidonly", "embonly", "merged"])
    pv.add_argument("--inter", required=True)
    pv.add_argument("--xfin-inter", default=None)
    pv.add_argument("--raw", required=True)
    p2 = sub.add_parser("w2verify")
    p2.add_argument("--cb-bin", required=True)
    p2.add_argument("--cb-side", required=True)
    p2.add_argument("--stderr", default=None)
    p2.add_argument("--layer", required=True, type=int)
    p4 = sub.add_parser("wm34")
    p4.add_argument("--cb-bin", required=True)
    p4.add_argument("--cb-side", required=True)
    p4.add_argument("--layer", required=True, type=int)
    p4.add_argument("--inter", required=True)
    p4.add_argument("--base", required=True, choices=["combined", "lidonly"])
    sub.add_parser("w2allwtype")
    sub.add_parser("w2allunits")
    pc2 = sub.add_parser("w2allcount")
    pc2.add_argument("--cb-bin", required=True)
    pc2.add_argument("--cb-side", required=True)
    pc2.add_argument("--stderr", required=True)
    pn1 = sub.add_parser("w2allnw1p")
    pn1.add_argument("--jsonl", required=True)
    pn1.add_argument("--probe-rows", required=True)
    pn1.add_argument("--stderr", required=True)
    pn1.add_argument("--label", required=True)
    pn2 = sub.add_parser("w2allnw2")
    pn2.add_argument("--jsonl1", required=True)
    pn2.add_argument("--inter1", required=True)
    pn2.add_argument("--cb-bin1", required=True)
    pn2.add_argument("--cb-side1", required=True)
    pn2.add_argument("--probe1", required=True)
    pn2.add_argument("--stderr1", required=True)
    pn2.add_argument("--jsonl2", required=True)
    pn2.add_argument("--inter2", required=True)
    pn2.add_argument("--cb-bin2", required=True)
    pn2.add_argument("--cb-side2", required=True)
    pn2.add_argument("--probe2", required=True)
    pn2.add_argument("--stderr2", required=True)
    p41 = sub.add_parser("w2allnw41")
    p41.add_argument("--inter", required=True)
    p41.add_argument("--cb-bin", required=True)
    p41.add_argument("--cb-side", required=True)
    p41.add_argument("--probe-rows", required=True)
    pro = sub.add_parser("w2allreadout")
    pro.add_argument("--inter", required=True)
    pro.add_argument("--cb-bin", required=True)
    pro.add_argument("--cb-side", required=True)
    args = ap.parse_args(argv)
    try:
        if args.cmd == "smoke":
            rc = do_smoke()
        elif args.cmd == "unit":
            local_env(); run_units(); rc = 0
        elif args.cmd == "m1":
            rc = do_m1()
        elif args.cmd == "k":
            rc = do_k()
        elif args.cmd == "kc":
            rc = do_kc()
        elif args.cmd == "b":
            rc = do_b()
        elif args.cmd == "wnw1":
            rc = do_wnw1(args)
        elif args.cmd == "wverify":
            rc = do_wverify(args)
        elif args.cmd == "w2verify":
            rc = do_w2verify(args)
        elif args.cmd == "wm34":
            rc = do_wm34(args)
        elif args.cmd == "w2allwtype":
            rc = do_w2allwtype()
        elif args.cmd == "w2allunits":
            rc = do_w2allunits()
        elif args.cmd == "w2allcount":
            rc = do_w2allcount(args)
        elif args.cmd == "w2allnw1p":
            rc = do_w2allnw1p(args)
        elif args.cmd == "w2allnw2":
            rc = do_w2allnw2(args)
        elif args.cmd == "w2allnw41":
            rc = do_w2allnw41(args)
        elif args.cmd == "w2allreadout":
            rc = do_w2allreadout(args)
        else:
            rc = 2
    except Refuse as r:
        log(f"LOCALPROBE_REFUSE field={r.field} detail={r.detail}")
        return 2
    except R.Refuse as r:
        log(f"LOCALPROBE_REFUSE field={r.field} detail={r.detail}")
        return 2
    except R.ToolFail as e:
        log(f"LOCALPROBE_TOOLFAIL detail={e}")
        return 3
    except Exception:
        traceback.print_exc()
        log("LOCALPROBE_TOOLFAIL detail=traceback_above")
        return 3
    log(f"LOCALPROBE_DONE cmd={args.cmd} rc={rc}")
    return rc


if __name__ == "__main__":
    sys.exit(main())
