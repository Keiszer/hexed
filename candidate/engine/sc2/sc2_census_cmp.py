#!/usr/bin/env python3
"""S-C2 WP-B3 census comparator (host-only): sc2_loader_audit TSV vs
gguf2_census C JSON vs census2.py JSON. Exact comparison of
(name, type, dims, nbytes) per tensor; prints a one-line summary and
exits nonzero on any mismatch. Usage:
  sc2_census_cmp.py <audit.tsv> <c-census.json> <py-census.json>"""
import json
import sys


def load_audit(path):
    out = {}
    order = []
    for line in open(path):
        if not line.startswith("CENSUS\t"):
            continue
        f = line.rstrip("\n").split("\t")
        # CENSUS name type typeid ndims dims... nbytes defmode altmode gate
        name, typ, tid, nd = f[1], f[2], int(f[3]), int(f[4])
        dims = [int(x) for x in f[5:5 + nd]]
        nbytes = int(f[5 + nd])
        out[name] = (typ, dims, nbytes)
        order.append(name)
    return out, order


def load_json(path):
    d = json.load(open(path))
    out = {}
    for t in d["tensors"]:
        out[t["name"]] = (t["type"], list(t["dims"]), int(t["nbytes"]))
    return out, d


def main():
    if len(sys.argv) != 4:
        print("usage: sc2_census_cmp.py <audit.tsv> <c.json> <py.json>")
        return 2
    a, _ = load_audit(sys.argv[1])
    c, dc = load_json(sys.argv[2])
    p, dp = load_json(sys.argv[3])
    bad = 0
    for label, x, y in (("audit-vs-C", a, c), ("C-vs-Py", c, p), ("audit-vs-Py", a, p)):
        if x != y:
            bad += 1
            only_x = set(x) - set(y)
            only_y = set(y) - set(x)
            diff = [k for k in x.keys() & y.keys() if x[k] != y[k]]
            print(f"CENSUS_CMP {label} MISMATCH only_left={len(only_x)} only_right={len(only_y)} diff_fields={len(diff)} sample={sorted(only_x | only_y | set(diff))[:5]}")
        else:
            print(f"CENSUS_CMP {label} EXACT tensors={len(x)}")
    # Qwen3 Q4_1 ffn_down coverage by name (present in all three)
    q41 = sorted(n for n, v in c.items() if v[0] == "Q4_1" and "ffn_down" in n)
    print(f"CENSUS_CMP q41_ffn_down count={len(q41)} names={q41}")
    print(f"CENSUS_CMP tensor_count C={dc['tensor_count']} Py={dp['tensor_count']} bytesums C={sum(v[2] for v in c.values())} audit={sum(v[2] for v in a.values())}")
    ok = bad == 0 and dc["tensor_count"] == dp["tensor_count"] == len(c) == len(a)
    print("CENSUS_CMP_RESULT " + ("PASS" if ok else "FAIL"))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
