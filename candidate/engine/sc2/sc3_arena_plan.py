#!/usr/bin/env python3
"""S-C3 Phase 2 arena plan generator (offline Python tool).

Reads the verified Phase-1 pack (manifest.json + blobs.bin, read-only),
asserts the corrected plan arithmetic (repack and residency),
computes an independent Python word-wise FNV-1a checksum per tensor
over blobs.bin slices (host_pack_cs), and emits plan_p1.tsv /
plan_f3.tsv for the C probe. This implementation is independent of
both C sides (probe host FNV and DSP dma_sum FNV).

Refusals (rc=2, named reason, nothing trusted written):
  HN1  blobs/manifest missing, wrong size, or sha256 pin mismatch
  HN2  manifest structure corrupt (count, dup idx/name, offsets
       beyond blobs/arena, F3-boundary straddle, wrong mode counts)
  HN3  any 2-arena plan request; strict-order 2x512 scan asserted
       empty; relocated 2x512 recorded as metadata only (margin 0)
  HN5  --check-size >= 2 GiB (dry run; no allocation ever issued)

Plan file format (tab separated):
  header: #SC3PLAN <key=value fields>  (arm, blobs_total, arenas,
          arenaN_total, arenaN_blobs, header_reserve, flag_class)
  rows:   plan_idx name mode_pack pack_off pack_len arena_id
          arena_off host_pack_cs(0x%016x)
  plan_idx is the pack-order enumeration 0..309 (list order in the
  Phase-1 manifest, whose own idx field is the original GGUF index
  and is not used here).
Output files are created with mode 'x' (absent-check); overwriting
an existing plan file is refused.
"""

import argparse
import hashlib
import json
import os
import struct
import sys

HEADER_RESERVE = 131072
BLOBS_TOTAL = 1072795648
P1_TOTAL = 1072926720
F3_TOTALS = [534668288, 510052352, 28468224]
F3_BLOBS = [534537216, 509921280, 28337152]
CAP512 = 536870912
LIMIT2GIB = 2147483648
MODE_COUNTS = {"628": 193, "731": 3, "670": 1, "RAW_1D": 113}
# Verified Phase-1 pins (run1, independent PASS). Runner passes these
# explicitly; scratch-manifest negatives may pass "none" explicitly.
PIN_MANIFEST_SHA256 = "2d67fc181ac44b59dbf987aed987f54b115a700a474e214b955a9410ba308806"
PIN_BLOBS_SHA256 = "122d1c399b32891eacd1d520242e2ec00f32bb9575b68df374761e9d7089baba"
MASK64 = (1 << 64) - 1
FNV_INIT = 14695981039346656037
FNV_PRIME = 1099511628211


def refuse(msg):
    print(f"SC3PLAN_REFUSE reason={msg}", flush=True)
    sys.exit(2)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(8 * 1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def fnv_of_slice(fobj, off, length):
    """Word-wise FNV-1a over fobj[off:off+length]; length % 8 == 0."""
    h = FNV_INIT
    remaining = length
    pos = off
    fobj.seek(off)
    while remaining > 0:
        chunk_len = remaining if remaining < 8 * 1024 * 1024 else 8 * 1024 * 1024
        data = fobj.read(chunk_len)
        if len(data) != chunk_len:
            refuse(f"short_read off={pos} want={chunk_len} got={len(data)}")
        for (w,) in struct.iter_unpack("<Q", data):
            h ^= w
            h = (h * FNV_PRIME) & MASK64
        remaining -= chunk_len
        pos += chunk_len
    return h


def arena_of_layer(layer):
    if layer == -2 or (0 <= layer <= 8):
        return 0
    if 9 <= layer <= 26:
        return 1
    if layer == 27 or layer == 9999:
        return 2
    return -1


def validate_manifest(manifest):
    tensors = manifest.get("tensors")
    if not isinstance(tensors, list) or len(tensors) != 310:
        refuse(f"tensor_count={0 if not isinstance(tensors, list) else len(tensors)} want=310")
    if manifest.get("header_reserve_bytes", HEADER_RESERVE) != HEADER_RESERVE:
        refuse(f"header_reserve={manifest.get('header_reserve_bytes')} want={HEADER_RESERVE}")
    pack = manifest.get("pack") or {}
    if pack.get("total_bytes") != BLOBS_TOTAL:
        refuse(f"pack_total={pack.get('total_bytes')} want={BLOBS_TOTAL}")

    # Manifest-recorded arena plans (if present) must match.
    plans = manifest.get("arena_plans") or {}
    p1 = (plans.get("plan_1gib_1arena") or {}).get("total_bytes")
    if p1 is not None and p1 != P1_TOTAL:
        refuse(f"manifest_p1_total={p1} want={P1_TOTAL}")
    p3 = plans.get("plan_512mib_3arena") or {}
    if p3.get("arena_total_bytes") is not None and list(p3["arena_total_bytes"]) != F3_TOTALS:
        refuse(f"manifest_f3_totals={p3.get('arena_total_bytes')} want={F3_TOTALS}")
    if p3.get("arena_blobs_bytes") is not None and list(p3["arena_blobs_bytes"]) != F3_BLOBS:
        refuse(f"manifest_f3_blobs={p3.get('arena_blobs_bytes')} want={F3_BLOBS}")

    names = set()
    manifest_idx_seen = set()
    mode_counts = {}
    expect_off = 0
    arena_seen = [0, 0, 0]      # blobs bytes consumed per F3 arena
    arena_start = [None, None, None]
    for i, t in enumerate(tensors):
        for key in ("idx", "name", "mode_pack", "pack_offset", "pack_nbytes",
                    "layer", "arena_id_512mib", "off_in_arena_512mib",
                    "arena_id_1gib", "off_in_arena_1gib"):
            if key not in t:
                refuse(f"idx={i} missing_field={key}")
        midx = t["idx"]
        if not isinstance(midx, int) or midx < 0 or midx > 309 or midx in manifest_idx_seen:
            refuse(f"idx={i} duplicate_or_bad_manifest_idx={midx}")
        manifest_idx_seen.add(midx)
        name = t["name"]
        if not isinstance(name, str) or not name or "\t" in name or "\n" in name:
            refuse(f"idx={i} bad_name")
        if name in names:
            refuse(f"idx={i} duplicate_name={name}")
        names.add(name)
        mode = t["mode_pack"]
        mode_counts[mode] = mode_counts.get(mode, 0) + 1
        off = t["pack_offset"]
        ln = t["pack_nbytes"]
        if not isinstance(off, int) or not isinstance(ln, int) or ln <= 0:
            refuse(f"idx={i} name={name} bad_pack_range off={off} len={ln}")
        if ln % 8 != 0:
            refuse(f"idx={i} name={name} pack_nbytes%8!=0 len={ln}")
        if off != expect_off:
            refuse(f"idx={i} name={name} pack_offset={off} want_contiguous={expect_off}")
        if off + ln > BLOBS_TOTAL:
            refuse(f"idx={i} name={name} pack_end_beyond_blobs end={off + ln}")
        expect_off = off + ln

        aid = arena_of_layer(t["layer"])
        if aid < 0:
            refuse(f"idx={i} name={name} bad_layer={t['layer']}")
        if t["arena_id_512mib"] != aid:
            refuse(f"idx={i} name={name} arena_id_512mib={t['arena_id_512mib']} "
                   f"want_layer_boundary={aid} (straddle_or_reorder)")
        if arena_start[aid] is None:
            arena_start[aid] = off
        want_off3 = HEADER_RESERVE + (off - arena_start[aid])
        if t["off_in_arena_512mib"] != want_off3:
            refuse(f"idx={i} name={name} off_in_arena_512mib={t['off_in_arena_512mib']} "
                   f"want={want_off3}")
        if want_off3 + ln > F3_TOTALS[aid]:
            refuse(f"idx={i} name={name} arena_end_beyond_total end={want_off3 + ln} "
                   f"arena={aid}")
        if t["arena_id_1gib"] != 0 or t["off_in_arena_1gib"] != HEADER_RESERVE + off:
            refuse(f"idx={i} name={name} p1_arena_fields mismatch")
        arena_seen[aid] += ln
    if expect_off != BLOBS_TOTAL:
        refuse(f"pack_end={expect_off} want={BLOBS_TOTAL}")
    if mode_counts != MODE_COUNTS:
        refuse(f"mode_counts={mode_counts} want={MODE_COUNTS}")
    if arena_seen != F3_BLOBS:
        refuse(f"f3_arena_blobs={arena_seen} want={F3_BLOBS}")

    # HN3 regression: strict-order 2x512 scan must be empty,
    # and the relocated construction must be exact metadata.
    feasible = 0
    prefix = 0
    prefixes = []
    for t in tensors:
        prefix += t["pack_nbytes"]
        prefixes.append(prefix)
    for h in (0, 4096, 65536, 131072):
        for pre in prefixes[:-1]:
            if pre + h <= CAP512 and (BLOBS_TOTAL - pre) <= CAP512:
                feasible += 1
    if feasible != 0:
        refuse(f"strict2_scan feasible={feasible} want=0")
    reloc = (plans.get("plan_2x512mib_relocated") or {})
    if reloc.get("arena_total_bytes") is not None:
        if list(reloc["arena_total_bytes"]) != [536870912, 536186880]:
            refuse(f"relocated_totals={reloc.get('arena_total_bytes')}")
        if list(reloc.get("arena_margin_bytes") or []) != [0, 684032]:
            refuse(f"relocated_margins={reloc.get('arena_margin_bytes')}")
    strict = (plans.get("plan_2x512mib_strict") or {})
    print(f"SC3PLAN_SCAN strict2_feasible=0 relocated_status="
          f"{reloc.get('status', 'FEASIBLE_NONSTRICT')} relocated_margin0=0 "
          f"manifest_strict_status={strict.get('status', 'INFEASIBLE')}")
    return tensors


def write_plan(path, arm, tensors, checksums):
    if os.path.lexists(path):
        refuse(f"output_exists={path}")
    if arm == "p1":
        fields = [f"arm=p1", f"blobs_total={BLOBS_TOTAL}", "arenas=1",
                  f"arena0_total={P1_TOTAL}", f"arena0_blobs={BLOBS_TOTAL}"]
    else:
        fields = [f"arm=f3", f"blobs_total={BLOBS_TOTAL}", "arenas=3"]
        for a in range(3):
            fields.append(f"arena{a}_total={F3_TOTALS[a]}")
            fields.append(f"arena{a}_blobs={F3_BLOBS[a]}")
    fields.append(f"header_reserve={HEADER_RESERVE}")
    fields.append("flag_class=DELAYED_NORMAL")
    lines = ["#SC3PLAN\t" + "\t".join(fields)]
    for i, t in enumerate(tensors):
        if arm == "p1":
            aid, aoff = 0, HEADER_RESERVE + t["pack_offset"]
        else:
            aid, aoff = t["arena_id_512mib"], t["off_in_arena_512mib"]
        lines.append("\t".join([
            str(i), t["name"], str(t["mode_pack"]), str(t["pack_offset"]),
            str(t["pack_nbytes"]), str(aid), str(aoff),
            f"0x{checksums[i]:016x}"]))
    lines.append(f"#SC3END tensors=310 arm={arm}")
    with open(path, "x") as f:
        f.write("\n".join(lines) + "\n")
    digest = sha256_file(path)
    print(f"SC3PLAN_OK arm={arm} tensors=310 blobs={BLOBS_TOTAL} "
          f"header_reserve={HEADER_RESERVE} file={path} sha256={digest}")
    return digest


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest")
    ap.add_argument("--blobs")
    ap.add_argument("--out-dir")
    ap.add_argument("--arm", choices=["p1", "f3", "both"], default="both",
                    help="default both; p1/f3 write a single plan")
    ap.add_argument("--expected-manifest-sha256", default=PIN_MANIFEST_SHA256,
                    help="hex pin, or 'none' for scratch-manifest tests")
    ap.add_argument("--expected-blobs-sha256", default=PIN_BLOBS_SHA256,
                    help="hex pin, or 'none' for scratch tests")
    ap.add_argument("--request-2arena", action="store_true",
                    help="HN3: request a 2-arena plan (must refuse)")
    ap.add_argument("--check-size", type=int, default=None,
                    help="HN5 dry run: refuse sizes >= 2 GiB, no allocation")
    args = ap.parse_args()

    if args.check_size is not None:
        if args.check_size >= LIMIT2GIB:
            print(f"SC3CHECK_SIZE size={args.check_size} verdict=REFUSED_GE_2GIB")
            return 2
        print(f"SC3CHECK_SIZE size={args.check_size} verdict=OK_LT_2GIB")
        return 0

    if not args.manifest or not args.blobs or not args.out_dir:
        ap.error("--manifest/--blobs/--out-dir required (or --check-size)")

    if not os.path.isfile(args.manifest):
        refuse(f"manifest_missing={args.manifest}")
    if not os.path.isfile(args.blobs):
        refuse(f"blobs_missing={args.blobs}")
    blobs_size = os.path.getsize(args.blobs)
    if blobs_size != BLOBS_TOTAL:
        refuse(f"blobs_size={blobs_size} want={BLOBS_TOTAL}")

    try:
        with open(args.manifest, "r") as f:
            manifest = json.load(f)
    except Exception as e:
        refuse(f"manifest_parse_error={e}")

    tensors = validate_manifest(manifest)

    if args.request_2arena:
        # HN3: strict scan already asserted empty above; relocated
        # plan is metadata only (margin-0, strict order given up).
        refuse("plan_2arena_refused strict2=INFEASIBLE "
               "relocated=FEASIBLE_NONSTRICT_metadata_only margin0=0")

    if args.expected_manifest_sha256 != "none":
        got = sha256_file(args.manifest)
        if got != args.expected_manifest_sha256:
            refuse(f"manifest_sha256={got} want_pin={args.expected_manifest_sha256}")
    if args.expected_blobs_sha256 != "none":
        got = sha256_file(args.blobs)
        if got != args.expected_blobs_sha256:
            refuse(f"blobs_sha256={got} want_pin={args.expected_blobs_sha256}")

    if not os.path.isdir(args.out_dir):
        refuse(f"out_dir_missing={args.out_dir}")
    for _arm in (["p1", "f3"] if args.arm == "both" else [args.arm]):
        _fn = "plan_p1.tsv" if _arm == "p1" else "plan_f3.tsv"
        if os.path.lexists(os.path.join(args.out_dir, _fn)):
            refuse(f"output_exists={os.path.join(args.out_dir, _fn)}")

    checksums = []
    with open(args.blobs, "rb") as f:
        for i, t in enumerate(tensors):
            checksums.append(fnv_of_slice(f, t["pack_offset"], t["pack_nbytes"]))
            if (i + 1) % 64 == 0 or i + 1 == len(tensors):
                print(f"SC3PLAN_FNV progress={i + 1}/310", flush=True)
    print(f"SC3PLAN_FNV done tensors=310")

    arms = ["p1", "f3"] if args.arm == "both" else [args.arm]
    for arm in arms:
        fname = "plan_p1.tsv" if arm == "p1" else "plan_f3.tsv"
        write_plan(os.path.join(args.out_dir, fname), arm, tensors, checksums)
    return 0


if __name__ == "__main__":
    sys.exit(main())
